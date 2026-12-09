"""Observer passivity verification tests.

Core invariant (R3.1): Observer must NEVER influence training outcomes.
We verify this by comparing rewards from two runs that are identical except
for whether Observer.log_* is called. Since Observer never touches RNG,
env, or agent state, the results must match.

Also tests:
  - Append-only logging (R3.2)
  - Valid JSON Lines format
  - No side effects on env/agent state
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dqn_agent import ReplayBuffer
from environment import SandboxEnv
from observer import Observer


_OBS_DIMS = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
_AGENTS = ["hunter_1", "hunter_2", "malware"]
_EPISODES = 1  # Single episode test for rigorous passivity check


def _create_agents() -> dict[str, Any]:
    """Create agents WITHOUT reseeding - caller must set RNG state first."""
    from agents import HunterAgent, MalwareAgent
    return {
        "hunter_1": HunterAgent(name="hunter_1", obs_dim=_OBS_DIMS["hunter_1"]),
        "hunter_2": HunterAgent(name="hunter_2", obs_dim=_OBS_DIMS["hunter_2"]),
        "malware":  MalwareAgent(obs_dim=_OBS_DIMS["malware"]),
    }


def _run_episodes(
    agents: dict[str, Any],
    env: SandboxEnv,
    num_episodes: int,
    observers: Observer | None,
) -> list[float]:
    """Run N episodes with given agents/env; optionally log via observers.

    Returns list of total rewards per episode.
    """
    rewards = []
    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        total_r = 0.0
        step = 0
        while not done and step < env.max_steps + 5:
            actions = {
                name: agents[name].select_action(obs[name])
                for name in _AGENTS
            }
            new_obs, r_map, done, info = env.step(actions)
            total_r += sum(r_map.values())
            for name in _AGENTS:
                agents[name].store_transition(
                    obs[name], actions[name], r_map[name], new_obs[name], done
                )
            if observers is not None:
                observers.log_step(ep, step, new_obs, actions, r_map, info)
            for a in agents.values():
                a.train_step()
            obs = new_obs
            step += 1
        if observers is not None:
            observers.log_episode_summary(
                ep, info.get("outcome"),
                {name: r_map[name] for name in _AGENTS},
                step,
                {name: agents[name].epsilon for name in _AGENTS},
            )
        for a in agents.values():
            a.decay_epsilon(ep)
        rewards.append(total_r)
    return rewards


class TestObserverPassivity:
    """R3.1: Observer must be provably passive (no influence on outcomes)."""

    def test_rewards_identical_with_and_without_observer(self, tmp_path):
        """Compare two runs with identical seeds: only observer calls differ.

        We run the observer logic inline in the same process but with a carefully
        controlled RNG state. The key insight is that the observer must not consume
        any RNG state itself - it only writes to files. If the observer is passive,
        the rewards should match exactly.
        """
        log_dir = str(tmp_path).replace("\\", "\\\\")

        # Use a single process with carefully controlled RNG state.
        # Seed BOTH numpy/torch AND Python's random module: SandboxEnv._build_graph
        # falls through to seed=None for gnp_random_graph, which uses Python's
        # unseeded random module — without seeding it, each run gets a different
        # graph topology and the reward comparison is meaningless.
        import random
        np.random.seed(42)
        torch.manual_seed(42)
        random.seed(42)
        initial_numpy = np.random.get_state()
        initial_torch = torch.get_rng_state().clone()
        initial_random = random.getstate()

        # Helper to run one episode
        def run_one_episode(use_observer: bool) -> float:
            # Restore RNG to initial state
            np.random.set_state(initial_numpy)
            torch.set_rng_state(initial_torch)
            random.setstate(initial_random)

            # Create fresh agents and env
            agents = _create_agents()
            for a in agents.values():
                a.epsilon = 0.0
            env = SandboxEnv(num_nodes=20, max_steps=200)

            if use_observer:
                observers = Observer(
                    steps_log_path=f"{log_dir}/steps.jsonl",
                    episodes_log_path=f"{log_dir}/episodes.jsonl",
                )
                obs = env.reset()
                done = False
                total_r = 0.0
                step = 0
                while not done and step < 205:
                    actions = {
                        name: agents[name].select_action(obs[name])
                        for name in ["hunter_1", "hunter_2", "malware"]
                    }
                    new_obs, r_map, done, info = env.step(actions)
                    total_r += sum(r_map.values())
                    for name in ["hunter_1", "hunter_2", "malware"]:
                        agents[name].store_transition(obs[name], actions[name], r_map[name], new_obs[name], done)
                    agents["hunter_1"].train_step()
                    agents["hunter_2"].train_step()
                    agents["malware"].train_step()
                    # Observer call - the only difference
                    observers.log_step(0, step, new_obs, actions, r_map, info)
                    obs = new_obs
                    step += 1
                observers.log_episode_summary(0, info.get("outcome"), {}, step, {})
                return total_r
            else:
                obs = env.reset()
                done = False
                total_r = 0.0
                step = 0
                while not done and step < 205:
                    actions = {
                        name: agents[name].select_action(obs[name])
                        for name in ["hunter_1", "hunter_2", "malware"]
                    }
                    new_obs, r_map, done, info = env.step(actions)
                    total_r += sum(r_map.values())
                    for name in ["hunter_1", "hunter_2", "malware"]:
                        agents[name].store_transition(obs[name], actions[name], r_map[name], new_obs[name], done)
                    agents["hunter_1"].train_step()
                    agents["hunter_2"].train_step()
                    agents["malware"].train_step()
                    obs = new_obs
                    step += 1
                return total_r

        # Run with and without observer
        np.random.set_state(initial_numpy)
        torch.set_rng_state(initial_torch)
        rewards_with = run_one_episode(use_observer=True)

        np.random.set_state(initial_numpy)
        torch.set_rng_state(initial_torch)
        random.setstate(initial_random)
        rewards_without = run_one_episode(use_observer=False)

        assert abs(rewards_with - rewards_without) < 1e-9, (
            f"Reward differs with/without observer "
            f"(with={rewards_with:.4f}, without={rewards_without:.4f}).\n"
            f"This indicates the observer has side effects (R3.1 violation)."
        )

    def test_append_only_behavior(self, tmp_path):
        """R3.2: Log files should only grow, never truncate/overwrite."""
        log_dir = str(tmp_path)
        observers = Observer(
            steps_log_path=f"{log_dir}/steps.jsonl",
            episodes_log_path=f"{log_dir}/episodes.jsonl",
        )
        np.random.seed(42)
        torch.manual_seed(42)
        agents = _create_agents()
        for a in agents.values():
            a.epsilon = 0.0

        env = SandboxEnv(num_nodes=20, max_steps=80)

        # First batch of episodes
        for ep in range(5):
            obs = env.reset()
            done = False
            step = 0
            while not done:
                actions = {
                    name: agents[name].select_action(obs[name])
                    for name in _AGENTS
                }
                new_obs, r, done, info = env.step(actions)
                observers.log_step(ep, step, new_obs, actions, r, info)
                obs = new_obs
                step += 1
            observers.log_episode_summary(ep, info.get("outcome"), {}, step, {})

        steps_before = (tmp_path / "steps.jsonl").stat().st_size
        episodes_before = (tmp_path / "episodes.jsonl").stat().st_size

        # Second batch
        for ep in range(5, 10):
            obs = env.reset()
            done = False
            step = 0
            while not done:
                actions = {
                    name: agents[name].select_action(obs[name])
                    for name in _AGENTS
                }
                new_obs, r, done, info = env.step(actions)
                observers.log_step(ep, step, new_obs, actions, r, info)
                obs = new_obs
                step += 1
            observers.log_episode_summary(ep, info.get("outcome"), {}, step, {})

        steps_after = (tmp_path / "steps.jsonl").stat().st_size
        episodes_after = (tmp_path / "episodes.jsonl").stat().st_size

        assert steps_after > steps_before, "steps.jsonl did not grow"
        assert episodes_after > episodes_before, "episodes.jsonl did not grow"

    def test_json_lines_format(self, tmp_path):
        """Every line in both log files must parse as valid JSON."""
        log_dir = str(tmp_path)
        observers = Observer(
            steps_log_path=f"{log_dir}/steps.jsonl",
            episodes_log_path=f"{log_dir}/episodes.jsonl",
        )
        np.random.seed(42)
        torch.manual_seed(42)
        agents = _create_agents()
        for a in agents.values():
            a.epsilon = 0.0

        env = SandboxEnv(num_nodes=20, max_steps=80)

        for ep in range(10):
            obs = env.reset()
            done = False
            step = 0
            while not done:
                actions = {
                    name: agents[name].select_action(obs[name])
                    for name in _AGENTS
                }
                new_obs, r, done, info = env.step(actions)
                observers.log_step(ep, step, new_obs, actions, r, info)
                obs = new_obs
                step += 1
            observers.log_episode_summary(ep, info.get("outcome"), {}, step, {})

        for filename in ["steps.jsonl", "episodes.jsonl"]:
            path = tmp_path / filename
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for line_num, line in enumerate(lines, 1):
                json.loads(line.rstrip())  # Will raise if invalid
            print(f"✅ {filename}: {len(lines)} valid JSON lines")


class TestObserverIntegration:
    """Observer logs expected fields correctly when wired in."""

    def test_step_logging_structure(self, tmp_path):
        """Each step log contains required fields."""
        log_dir = str(tmp_path)
        observers = Observer(
            steps_log_path=f"{log_dir}/steps.jsonl",
            episodes_log_path=f"{log_dir}/episodes.jsonl",
        )
        np.random.seed(42)
        torch.manual_seed(42)
        agents = _create_agents()
        for a in agents.values():
            a.epsilon = 0.0

        env = SandboxEnv(num_nodes=20, max_steps=80)
        obs = env.reset()
        done = False
        step = 0
        while not done and step < 10:
            actions = {
                name: agents[name].select_action(obs[name])
                for name in _AGENTS
            }
            new_obs, r, done, info = env.step(actions)
            observers.log_step(0, step, new_obs, actions, r, info)
            obs = new_obs
            step += 1

        steps_file = tmp_path / "steps.jsonl"
        lines = steps_file.read_text().splitlines()
        assert len(lines) > 0, "steps.jsonl is empty"
        for line in lines:
            data = json.loads(line)
            assert "step" in data
            assert "actions" in data
            assert "rewards" in data
            assert "info" in data

    def test_episode_logging_structure(self, tmp_path):
        """Each episode log contains required fields."""
        log_dir = str(tmp_path)
        observers = Observer(
            steps_log_path=f"{log_dir}/steps.jsonl",
            episodes_log_path=f"{log_dir}/episodes.jsonl",
        )
        np.random.seed(42)
        torch.manual_seed(42)
        agents = _create_agents()
        for a in agents.values():
            a.epsilon = 0.0

        env = SandboxEnv(num_nodes=20, max_steps=80)

        for ep in range(3):
            obs = env.reset()
            done = False
            step = 0
            total_r = 0.0
            while not done:
                actions = {
                    name: agents[name].select_action(obs[name])
                    for name in _AGENTS
                }
                new_obs, r, done, info = env.step(actions)
                total_r += sum(r.values())
                obs = new_obs
                step += 1
            observers.log_episode_summary(
                ep, info.get("outcome"), {"total": total_r}, step,
                {name: agents[name].epsilon for name in _AGENTS},
            )

        episodes_file = tmp_path / "episodes.jsonl"
        lines = episodes_file.read_text().splitlines()
        assert len(lines) == 3, f"expected 3 episode log lines, got {len(lines)}"
        for line in lines:
            data = json.loads(line)
            assert "episode" in data
            assert "outcome" in data
            assert "duration_steps" in data
            assert "epsilon_values" in data


# Minimal mapping used by helper functions above.
a_cfg = {
    "hunter_1": {"id": "hunter_1"},
    "hunter_2": {"id": "hunter_2"},
    "malware":  {"id": "malware"},
}
