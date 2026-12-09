"""Phase 4 checkpoint helpers + minimal training loop.

Imports from agents.py / dqn_agent.py only — does NOT import environment.py
directly; dimensions are discovered from env inside the caller / test.

Naming convention (used everywhere in this phase and later):
    Latest weights : checkpoints/{agent_name}.pt
    Episode snap   : checkpoints/{agent_name}_ep{episode:05d}.pt
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from checkpoint_utils import CHECKPOINT_DIR, checkpoint_path


# ── Re-loadable entry point ───────────────────────────────────────────────────
def load_or_init_all(agent_names: list, obs_dims: dict) -> dict[str, dict]:
    """Load existing checkpoints or instantiate fresh agents.

    Returns {name: {"agent": ..., "source": "loaded"|"fresh"}}.
    """
    from agents import HunterAgent, MalwareAgent  # local import to avoid circularity
    result: dict[str, dict] = {}
    for name in agent_names:
        path = checkpoint_path(name)
        if os.path.isfile(path):
            if name.startswith("hunter"):
                agent = HunterAgent(name=name, obs_dim=obs_dims[name])
            else:
                agent = MalwareAgent(obs_dim=obs_dims[name])
            agent.load(path)
            print(f"[{name}] loaded checkpoint from {path}")
            result[name] = {"agent": agent, "source": "loaded"}
        else:
            if name.startswith("hunter"):
                agent = HunterAgent(name=name, obs_dim=obs_dims[name])
            else:
                agent = MalwareAgent(obs_dim=obs_dims[name])
            print(f"[{name}] starting fresh (no checkpoint at {path})")
            result[name] = {"agent": agent, "source": "fresh"}
    return result


def save_all_agents(agents: dict, episode: Optional[int] = None) -> None:
    """Persist all agent checkpoints; optionally also write episode stamps."""
    for name, info in agents.items():
        path = checkpoint_path(name, episode=episode)
        info["agent"].save(path)
        snap_tag = f" (snap ep {episode})" if episode is not None else ""
        print(f"[save] {name} -> {path}{snap_tag}")


def run_training_loop(
    num_episodes: int = 30,
    save_every_n: int = 10,
    interrupt_at: Optional[int] = None,
) -> dict:
    """Standard training loop with try/finally → always save on exit.

    Parameters
    ----------
    num_episodes : int
        How many episodes to train (default 30 — fast for Phase 4 tests).
    save_every_n : int
        Save episode-stamped snapshots every N episodes.
    interrupt_at : int | None
        If provided, raise KeyboardInterrupt at this episode number so callers
        can exercise RULES.md R5.1 (save-on-interruption path).

    Returns
    -------
    dict
        {name: {"agent": <DQNAgent>, ...}} — the current agent dictionary.
    """
    from environment import SandboxEnv
    import config  # noqa — provides EPSILON_START etc. for logging

    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
    agents = load_or_init_all(["hunter_1", "hunter_2", "malware"], obs_dims)
    agent_config = {
        "hunter_1": {"id": "hunter_1"},
        "hunter_2": {"id": "hunter_2"},
        "malware":  {"id": "malware"},
    }

    rewards_history: dict[str, list[float]] = {n: [] for n in agents}

    try:
        for ep in range(num_episodes):
            env = SandboxEnv(num_nodes=20, max_steps=80)
            obs = env.reset()
            done = False
            step_rewards: dict[str, float] = {n: 0.0 for n in agents}
            step = 0
            while not done and step < env.max_steps + 5:
                actions = {}
                for name in agents:
                    actions[name] = agents[name]["agent"].select_action(obs[agent_config[name]["id"]])
                new_obs, rewards_map, done, _info = env.step(actions)
                for name in agents:
                    step_rewards[name] += rewards_map[name]
                    agents[name]["agent"].store_transition(
                        obs[agent_config[name]["id"]],
                        actions[name],
                        rewards_map[name],
                        new_obs[agent_config[name]["id"]],
                        done,
                    )
                obs = new_obs
                step += 1
            for name in agents:
                agents[name]["agent"].decay_epsilon(ep)
                rewards_history[name].append(step_rewards[name])
            print(f"  ep {ep:3d} | h1={step_rewards['hunter_1']:+7.2f}  "
                  f"h2={step_rewards['hunter_2']:+7.2f}  m={step_rewards['malware']:+7.2f}  "
                  f"ε={agents['hunter_1']['agent'].epsilon:.3f}")
            if interrupt_at is not None and ep == interrupt_at:
                print(f"[intentional interrupt at episode {ep}]")
                raise KeyboardInterrupt("phase 4 test trigger")
            if (ep + 1) % save_every_n == 0:
                save_all_agents(agents, episode=ep)
    except KeyboardInterrupt:
        print("[interrupt received — saving before exit]")
        raise
    finally:
        save_all_agents(agents)
        print("\nTraining complete.")
    return agents
