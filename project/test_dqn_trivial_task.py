"""Tests for dqn_agent.py — fully decoupled from environment.py.

Contains:
  - Pytest unit tests for ReplayBuffer, select_action, train_step, decay, save/load.
  - A standalone trivial-task validation (run as ``python test_dqn_trivial_task.py``)
    that trains a DQN agent on a 1D line-with-target and asserts learning occurred.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dqn_agent import SCHEMA_VERSION, DQNAgent, ReplayBuffer


# ── Pytest unit tests ──────────────────────────────────────────────────────────
@pytest.fixture
def agent():
    """Small DQN so training is fast in CI."""
    return DQNAgent(obs_dim=4, action_dim=2, name="test")


def test_replay_buffer_push_and_len(agent):
    buf = agent.replay_buffer
    assert len(buf) == 0
    buf.push(np.zeros(4), 0, 1.0, np.ones(4), False)
    assert len(buf) == 1
    buf.push(np.ones(4), 1, 2.0, np.zeros(4), True)
    assert len(buf) == 2


def test_replay_buffer_circular(agent):
    buf = agent.replay_buffer
    cap = buf.capacity
    for i in range(cap + 5):
        buf.push(np.full(4, float(i)), 0, 0.0, np.full(4, 0.0), False)
    assert len(buf) == cap
    _, actions, _, _, _ = buf.sample(64)
    assert actions.shape == (64, 1)


def test_replay_buffer_sample_error(agent):
    buf = agent.replay_buffer
    with pytest.raises(RuntimeError, match="buffer has 0 samples"):
        buf.sample(1)


def test_select_action_1d_obs(agent):
    obs = np.zeros(4)
    act = agent.select_action(obs)
    assert isinstance(act, int) and 0 <= act < 2


def test_select_action_greedy_when_epsilon_zero(agent):
    agent.epsilon = 0.0
    obs = np.zeros(4)
    acts = {agent.select_action(obs) for _ in range(10)}
    assert len(acts) == 1  # deterministic when epsilon=0


def test_train_step_returns_none_when_empty(agent):
    assert agent.train_step() is None


def test_train_step_returns_float_after_fill(agent):
    for _ in range(64):
        agent.store_transition(np.zeros(4), 0, 0.0, np.ones(4), False)
    loss = agent.train_step()
    assert isinstance(loss, float) and loss > 0.0


def test_decay_epsilon_linear(agent):
    start = agent.epsilon
    for ep in range(100):
        agent.decay_epsilon(ep)
    assert agent.epsilon < start
    assert agent.epsilon >= 0.0


def test_save_load_roundtrip(tmp_path, agent):
    p = tmp_path / "ckpt.pt"
    agent.save(str(p))
    fresh = DQNAgent(obs_dim=4, action_dim=2, name="fresh")
    fresh.load(str(p))
    # Fix both to greedy mode so random initialisations don't cause divergence.
    agent.epsilon = 0.0
    fresh.epsilon = 0.0
    obs = np.random.randn(4)
    assert fresh.select_action(obs) == agent.select_action(obs)


def test_save_load_schema_mismatch_raises(agent, tmp_path):
    p = tmp_path / "bad.pt"
    agent.save(str(p))
    ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
    ckpt["schema_version"] = 99
    torch.save(ckpt, str(p))
    fresh = DQNAgent(obs_dim=4, action_dim=2)
    with pytest.raises(ValueError, match="Schema version mismatch"):
        fresh.load(str(p))


def test_networks_on_cpu(agent):
    params = set(p.device.type for p in agent.q_network.parameters())
    assert params == {"cpu"}


# ── Standalone trivial-task validation ────────────────────────────────────────
N = 10              # positions 0..9
TARGET = 9
MAX_STEPS = 50
TRAIN_EPISODES = 300
EVAL_EPISODES = 50
OUTER_DIR = Path(__file__).resolve().parent


class TrivialEnv:
    """1D line: agent starts at a random position, moves left/right, target at one end."""

    def __init__(self):
        self.n = N
        self.target = TARGET
        self.max_steps = MAX_STEPS

    def reset(self):
        self.pos = random.randrange(self.n)
        self.steps = 0
        v = np.zeros(self.n, dtype=np.float32)
        v[self.pos] = 1.0
        return v

    def step(self, action: int):
        if action == 0:
            self.pos = max(0, self.pos - 1)
        else:
            self.pos = min(self.n - 1, self.pos + 1)
        self.steps += 1
        done = self.pos == self.target or self.steps >= self.max_steps
        reward = 10.0 if self.pos == self.target else -1.0
        v = np.zeros(self.n, dtype=np.float32)
        v[self.pos] = 1.0
        return v, reward, done


def run_validation() -> None:
    env = TrivialEnv()
    agent = DQNAgent(obs_dim=N, action_dim=2, name="trivial_hunter")

    rewards_per_episode: list[float] = []
    for ep in range(TRAIN_EPISODES):
        obs = env.reset()
        total_reward = 0.0
        for _ in range(env.max_steps):
            action = agent.select_action(obs)
            next_obs, reward, done = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, done)
            obs = next_obs
            total_reward += reward
            if done:
                break
        agent.train_step()
        agent.decay_epsilon(ep)
        rewards_per_episode.append(total_reward)

    first20 = float(np.mean(rewards_per_episode[:20]))
    last20 = float(np.mean(rewards_per_episode[-20:]))
    print(f"Average reward first 20 episodes : {first20:.2f}")
    print(f"Average reward last  20 episodes : {last20:.2f}")
    print(f"Epsilon at end                    : {agent.epsilon:.4f}")
    assert last20 > first20, (
        f"DQN did not improve: first20={first20:.2f}, last20={last20:.2f}"
    )

    eval_rewards = []
    for _ in range(EVAL_EPISODES):
        obs = env.reset()
        total = 0.0
        for _ in range(env.max_steps):
            action = agent.select_action(obs)
            obs, r, done = env.step(action)
            total += r
            if done:
                break
        eval_rewards.append(total)
    print(f"Eval average reward (epsilon=0)   : {np.mean(eval_rewards):.2f}")

    save_path = OUTER_DIR / ".tmp_dqn_validation.pt"
    agent.save(str(save_path))
    loaded = DQNAgent(obs_dim=N, action_dim=2, name="loaded")
    loaded.load(str(save_path))
    loaded.epsilon = 0.0
    test_obs = np.zeros(N, dtype=np.float32)
    test_obs[3] = 1.0
    assert loaded.select_action(test_obs) == agent.select_action(test_obs)
    print(f"Save/load round-trip              : OK")
    save_path.unlink(missing_ok=True)

    # Schema-mismatch check: load valid ckpt, corrupt version, re-save as bad_path.
    bad_path = OUTER_DIR / ".tmp_dqn_bad_schema.pt"
    ckpt = torch.load(str(save_path.with_suffix("")), map_location="cpu", weights_only=True) if False else {}
    agent.save(str(bad_path))
    ckpt = torch.load(str(bad_path), map_location="cpu", weights_only=True)
    ckpt["schema_version"] = 999
    torch.save(ckpt, bad_path)
    try:
        loaded2 = DQNAgent(obs_dim=N, action_dim=2)
        try:
            loaded2.load(str(bad_path))
            raise AssertionError("should have raised ValueError")
        except ValueError as exc:
            print(f"Schema mismatch error             : OK ({exc})")
    finally:
        bad_path.unlink(missing_ok=True)

    print("\nAll checks passed.")


if __name__ == "__main__":
    run_validation()
