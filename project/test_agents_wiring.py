"""Wiring tests: confirm agents.py correctly bridges SandboxEnv and DQNAgent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import SandboxEnv
from agents import HunterAgent, MalwareAgent, MOVE_OFFSET


def _dims(env: SandboxEnv) -> tuple[int, int, int]:
    """Return (hunter_obs_dim, malware_obs_dim, action_dim)."""
    obs = env.reset()
    h_dim = len(obs["hunter_1"])
    m_dim = len(obs["malware"])
    return h_dim, m_dim, MOVE_OFFSET + 3  # hunter action dim = max; malware = +2


# ── 1. Shape correctness ───────────────────────────────────────────────────────
def test_obs_dims_match():
    env = SandboxEnv(num_nodes=20, connectivity=0.3)
    obs = env.reset()
    h_dim, m_dim, _ = _dims(env)
    assert len(obs["hunter_1"]) == h_dim
    assert len(obs["malware"]) == m_dim
    assert h_dim != m_dim  # asymmetry is intentional


# ── 2. Independent hunter instances ────────────────────────────────────────────
def test_two_hunters_are_independent():
    """Two HunterAgent objects must not share weights — RULES.md R4.2."""
    env = SandboxEnv(num_nodes=10)
    h1_dim, _, _ = _dims(env)
    h1 = HunterAgent(name="hunter_1", obs_dim=h1_dim)
    h2 = HunterAgent(name="hunter_2", obs_dim=h1_dim)
    # Different optimizer states → different ids; same random init would still
    # give distinct Parameter object IDs immediately after construction because
    # each nn.Module gets its own parameter tensors.
    assert h1.q_network is not h2.q_network
    assert h1.replay_buffer is not h2.replay_buffer
    assert h1.optimizer is not h2.optimizer


# ── 3. Full episode loop ───────────────────────────────────────────────────────
@pytest.mark.parametrize("n_episodes", [20])
def test_three_episode_loop(n_episodes):
    env = SandboxEnv(num_nodes=20, max_steps=500)  # larger graph → longer episodes; 500 ≥ BATCH_SIZE
    h1_dim, m_dim, h_action_dim = _dims(env)
    # Malware action dim is one less than hunter (no communicate action).
    m_action_dim = MOVE_OFFSET + 2

    hunter_1 = HunterAgent(name="hunter_1", obs_dim=h1_dim)
    # Two cooperating agents — separate instances, not shared.
    hunter_2 = HunterAgent(name="hunter_2", obs_dim=h1_dim)
    malware = MalwareAgent(obs_dim=m_dim)

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        steps = 0
        loss_seen = False
        while not done and steps < env.max_steps + 5:
            a_h1 = hunter_1.select_action(obs["hunter_1"])
            a_h2 = hunter_2.select_action(obs["hunter_2"])
            a_m = malware.select_action(obs["malware"])
            new_obs, rewards, done, info = env.step({
                "hunter_1": a_h1, "hunter_2": a_h2, "malware": a_m,
            })
            hunter_1.store_transition(obs["hunter_1"], a_h1, rewards["hunter_1"],
                                      new_obs["hunter_1"], done)
            hunter_2.store_transition(obs["hunter_2"], a_h2, rewards["hunter_2"],
                                      new_obs["hunter_2"], done)
            malware.store_transition(obs["malware"], a_m, rewards["malware"],
                                     new_obs["malware"], done)
            if hunter_1.train_step() is not None:
                loss_seen = True
            if hunter_2.train_step() is not None:
                loss_seen = True
            if malware.train_step() is not None:
                loss_seen = True
            obs = new_obs
            steps += 1
        # After a few episodes the buffers should be large enough for training.
        # Episodes can be short (~20-30 steps), so buffer may not fill until ep 3.
        if ep >= 3:
            assert loss_seen, "training should kick in once replay buffer has enough samples"
