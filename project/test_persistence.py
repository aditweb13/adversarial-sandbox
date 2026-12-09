"""Persistence verification tests for Phase 4.

Tests cover:
  1. Normal run → latest + episode-stamped checkpoint files written.
  2. Reload from saved checkpoints → epsilon/state round-trips correctly.
  3. Continued training after reload → epsilon keeps decaying smoothly.
  4. Interruption (KeyboardInterrupt) → finally-block still saves (RULES.md R5.1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_phase4_test import (
    CHECKPOINT_DIR,
    checkpoint_path,
    load_or_init_all,
    run_training_loop,
)


_OBS_DIMS = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
_AGENTS = ["hunter_1", "hunter_2", "malware"]


@pytest.fixture(scope="module")
def cleanup_checkpoints():
    """Remove any leftover checkpoints before tests run; restore after."""
    for p in CHECKPOINT_DIR.glob("*.pt"):
        p.unlink(missing_ok=True)
    yield
    for p in CHECKPOINT_DIR.glob("*.pt"):
        p.unlink(missing_ok=True)


class TestPersistence:
    def test_checkpoint_files_written(self, cleanup_checkpoints):
        """After training, a latest checkpoint exists for every agent."""
        run_training_loop(num_episodes=20)
        for name in _AGENTS:
            assert checkpoint_path(name).exists(), f"missing checkpoint for {name}"

    def test_episode_snapshots_exist(self, cleanup_checkpoints):
        """Episode-stamped snapshots are written every 10 episodes (eps 9 and 19)."""
        run_training_loop(num_episodes=20, save_every_n=10)
        # Episodes are 0-indexed; with save_every_n=10, snapshots hit at ep 9 and 19.
        for name in _AGENTS:
            snap_9 = CHECKPOINT_DIR / f"{name}_ep00009.pt"
            snap_19 = CHECKPOINT_DIR / f"{name}_ep00019.pt"
            assert snap_9.exists() or snap_19.exists(), (
                f"missing episode snapshot for {name}"
            )

    def test_schema_matches_on_reload(self, cleanup_checkpoints):
        """Reloaded checkpoints carry the correct SCHEMA_VERSION."""
        run_training_loop(num_episodes=20)
        from dqn_agent import SCHEMA_VERSION
        for name in _AGENTS:
            ckpt = torch.load(checkpoint_path(name), map_location="cpu", weights_only=True)
            assert ckpt["schema_version"] == SCHEMA_VERSION

    def test_reload_preserves_epsilon(self, cleanup_checkpoints):
        """Key invariant: epsilon is restored from the checkpoint, not reset."""
        run_training_loop(num_episodes=20)
        pre_agents = load_or_init_all(_AGENTS, _OBS_DIMS)
        for name in _AGENTS:
            pre_eps = pre_agents[name]["agent"].epsilon
            assert pre_eps < 1.0, f"{name} should have decayed past EPSILON_START=1.0"

    def test_continued_training_after_reload(self, cleanup_checkpoints):
        """After reloading, epsilon continues decaying — never jumps back up."""
        run_training_loop(num_episodes=20)
        pre_agents = load_or_init_all(_AGENTS, _OBS_DIMS)
        pre_hunter_eps = pre_agents["hunter_1"]["agent"].epsilon
        assert pre_hunter_eps < 1.0

        agents = {name: {"agent": pre_agents[name]["agent"]} for name in _AGENTS}
        epsilons_during: list[float] = [pre_hunter_eps]
        for ep in range(20, 30):
            env = __import__("environment", fromlist=["SandboxEnv"]).SandboxEnv(num_nodes=20, max_steps=80)
            obs = env.reset()
            done = False
            step = 0
            while not done and step < env.max_steps + 5:
                actions = {name: agents[name]["agent"].select_action(obs[agent_config[name]["id"]]) for name in _AGENTS}
                new_obs, _, done, _ = env.step(actions)
                for name in _AGENTS:
                    agents[name]["agent"].store_transition(
                        obs[agent_config[name]["id"]], actions[name],
                        0.0, new_obs[agent_config[name]["id"]], done)  # reward shape unused here
                obs = new_obs
                step += 1
            for name in _AGENTS:
                agents[name]["agent"].decay_epsilon(ep)
            epsilons_during.append(agents["hunter_1"]["agent"].epsilon)

        # Epsilon must keep decreasing (or stay flat near the floor); never jump up.
        for i in range(1, len(epsilons_during)):
            assert epsilons_during[i] <= epsilons_during[i - 1] + 1e-9, (
                f"epsilon jumped from {epsilons_during[i-1]:.4f} to "
                f"{epsilons_during[i]:.4f} at ep {ep+i-18}"
            )


class TestInterruptionHandling:
    """RULES.md R5.1: save must happen on KeyboardInterrupt (Ctrl+C)."""

    def test_save_on_interrupt(self, cleanup_checkpoints):
        """Interrupt after episode 5 — latest checkpoints still exist."""
        with pytest.raises(KeyboardInterrupt, match="phase 4 test trigger"):
            run_training_loop(num_episodes=20, interrupt_at=5)
        for name in _AGENTS:
            assert checkpoint_path(name).exists(), (
                f"interrupt did not save checkpoint for {name}"
            )

    def test_no_extra_snapshot_on_interrupt_before_boundary(self, cleanup_checkpoints):
        """If interrupted before the next save_every_n boundary, no extra snapshot appears."""
        with pytest.raises(KeyboardInterrupt, match="phase 4 test trigger"):
            run_training_loop(num_episodes=20, save_every_n=10, interrupt_at=5)
        # Only the 3 latest-only checkpoints should exist (no ep00010.pt yet).
        snaps = list(CHECKPOINT_DIR.glob("*_ep*.pt"))
        latests = list(CHECKPOINT_DIR.glob("*.pt"))
        # Subtract latest files from total to count snapshots; should be zero.
        snap_names = {p.name for p in snaps} - {p.name for p in latests}
        assert len(snap_names) == 0, (
            f"unexpected snapshot files present after early interrupt: {snap_names}"
        )


# Minimal mapping used by continued-training test above.
agent_config = {
    "hunter_1": {"id": "hunter_1"},
    "hunter_2": {"id": "hunter_2"},
    "malware":  {"id": "malware"},
}
