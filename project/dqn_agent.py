"""Generic PyTorch DQN implementation — role-agnostic, no environment dependency."""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple

import config


SCHEMA_VERSION = 1


# ── QNetwork ───────────────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    """Simple MLP: Linear → ReLU × (hidden_layers) → Linear (no activation).

    Output shape is ``(batch, action_dim)`` containing raw Q-values per action.
    Dimensions are set at construction time so the same class can serve hunters
    and malware with different observation/action spaces.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Optional[list] = None) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        sizes = list(hidden_sizes) if hidden_sizes else list(config.HIDDEN_LAYER_SIZES)
        prev = obs_dim
        for h in sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, obs_dim) → (batch, action_dim)."""
        return self.net(x)


# ── ReplayBuffer ───────────────────────────────────────────────────────────────
class ReplayBuffer:
    """Fixed-size circular buffer storing transitions.

    States/next_states are kept as Python lists then stacked into float tensors
    on sample — this avoids the ``np.object_`` dtype trap when observations have
    varying shapes across agents.
    """

    def __init__(self, capacity: int = config.REPLAY_BUFFER_SIZE) -> None:
        self.capacity = capacity
        self._states: list[np.ndarray] = []
        self._actions: list[int] = []
        self._rewards: list[float] = []
        self._next_states: list[np.ndarray] = []
        self._dones: list[bool] = []

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        if len(self._states) < self.capacity:
            self._states.append(np.asarray(state, dtype=np.float32))
            self._actions.append(action)
            self._rewards.append(reward)
            self._next_states.append(np.asarray(next_state, dtype=np.float32))
            self._dones.append(done)
        else:
            idx = len(self._states) % self.capacity
            self._states[idx] = np.asarray(state, dtype=np.float32)
            self._actions[idx] = action
            self._rewards[idx] = reward
            self._next_states[idx] = np.asarray(next_state, dtype=np.float32)
            self._dones[idx] = done

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        size = len(self._states)
        if size < batch_size:
            raise RuntimeError(
                f"buffer has {size} samples but batch_size={batch_size}"
            )
        indices = np.random.choice(size, batch_size, replace=False)

        states = torch.as_tensor(
            np.stack([self._states[i] for i in indices]), device=config.DEVICE
        )
        actions = torch.as_tensor(
            [self._actions[i] for i in indices], device=config.DEVICE
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            [self._rewards[i] for i in indices], device=config.DEVICE
        ).unsqueeze(1)
        next_states = torch.as_tensor(
            np.stack([self._next_states[i] for i in indices]), device=config.DEVICE
        )
        dones = torch.as_tensor(
            [float(self._dones[i]) for i in indices], device=config.DEVICE
        ).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self._states)


# ── DQNAgent ───────────────────────────────────────────────────────────────────
class DQNAgent:
    """Role-agnostic DQN agent. Subclass in Phase 3 for hunter/malware specifics."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        name: str = "agent",
        device: Optional[torch.device] = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.name = name
        self.device = device or config.DEVICE

        self.q_network = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_network = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # never trained directly

        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(), lr=config.LEARNING_RATE
        )
        self.replay_buffer = ReplayBuffer(config.REPLAY_BUFFER_SIZE)
        self.epsilon = config.EPSILON_START
        self.gamma = config.GAMMA
        self.train_step_count = 0

    # ── action selection ─────────────────────────────────────────────────────
    def select_action(self, obs: np.ndarray) -> int:
        """Epsilon-greedy action over [0, action_dim).

        Handles a plain 1-D ``obs`` (single timestep, no batch dim).
        """
        if np.random.random() < self.epsilon:
            return int(np.random.randint(self.action_dim))

        with torch.no_grad():
            tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            self.q_network.eval()
            q_vals = self.q_network(tensor)
            self.q_network.train()
            return int(q_vals.argmax(dim=1).item())

    # ── transition storage ───────────────────────────────────────────────────
    def store_transition(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool
    ) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    # ── training step ────────────────────────────────────────────────────────
    def train_step(self) -> Optional[float]:
        """Perform one gradient update. Returns loss scalar or None if buffer too small."""
        if len(self.replay_buffer) < config.BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(config.BATCH_SIZE)

        # Current Q for taken actions
        q_current = self.q_network(states).gather(1, actions)

        # DQN target: r + γ·max_a' Q_target(s',a') · (1 - done)
        with torch.no_grad():
            q_next = self.target_network(next_states).max(1)[0].unsqueeze(1)
            targets = rewards + self.gamma * q_next * (1.0 - dones)

        # Huber loss is preferred over MSE for DQN: it is less sensitive to
        # outliers in sparse-reward settings (large TD-errors early on), while
        # remaining quadratic near zero for stable convergence.
        loss = nn.SmoothL1Loss()(q_current, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_step_count += 1
        if self.train_step_count % config.TARGET_NETWORK_SYNC_EVERY == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    # ── epsilon decay ─────────────────────────────────────────────────────────
    def decay_epsilon(self, episode: int) -> None:
        """Linear decay from EPSILON_START toward EPSILON_END over
        EPSILON_DECAY_EPISODES episodes, floored at EPSILON_END."""
        progress = min(episode / max(config.EPSILON_DECAY_EPISODES, 1), 1.0)
        self.epsilon = config.EPSILON_END + (config.EPSILON_START - config.EPSILON_END) * (1.0 - progress)

    # ── persistence ───────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        torch.save(
            {
                "schema_version": SCHEMA_VERSION,
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "train_step_count": self.train_step_count,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: checkpoint has v{checkpoint.get('schema_version')}, "
                f"expected v{SCHEMA_VERSION}. Do not silently proceed."
            )
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.train_step_count = checkpoint["train_step_count"]
        self.target_network.eval()
