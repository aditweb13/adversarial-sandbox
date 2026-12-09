"""Observer-integrated training loop for Phase 5.

Copies Phase 4 structure but adds Observer calls to prove logging is passive.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import config
from observer import Observer
from train_phase4_test import (
    CHECKPOINT_DIR,
    checkpoint_path,
    load_or_init_all,
    save_all_agents,
)


def run_training_loop_with_observer(
    num_episodes: int = 30,
    save_every_n: int = 10,
    interrupt_at: Optional[int] = None,
) -> None:
    """Training loop with Observer logging — same logic as Phase 4, but logs steps/episodes.

    Parameters
    ----------
    num_episodes : int
        How many episodes to train.
    save_every_n : int
        Save episode-stamped snapshots every N episodes.
    interrupt_at : int | None
        Raise KeyboardInterrupt at this episode for testing interrupt handling.
    """
    from environment import SandboxEnv
    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
    agents = load_or_init_all(["hunter_1", "hunter_2", "malware"], obs_dims)
    observer = Observer()
    agent_config = {
        "hunter_1": {"id": "hunter_1"},
        "hunter_2": {"id": "hunter_2"},
        "malware":  {"id": "malware"},
    }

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
                new_obs, rewards_map, done, info = env.step(actions)
                for name in agents:
                    step_rewards[name] += rewards_map[name]
                    agents[name]["agent"].store_transition(
                        obs[agent_config[name]["id"]],
                        actions[name],
                        rewards_map[name],
                        new_obs[agent_config[name]["id"]],
                        done,
                    )
                # Log this step (after env.step() so info is updated)
                observer.log_step(
                    episode=ep,
                    step=step,
                    observations=new_obs,
                    actions=actions,
                    rewards=rewards_map,
                    info=info,
                )
                obs = new_obs
                step += 1
            for name in agents:
                agents[name]["agent"].decay_epsilon(ep)
                # Track per-episode total reward for summary
                step_rewards[name] = sum(step_rewards.values())
            # Log episode summary
            observer.log_episode_summary(
                episode=ep,
                outcome=info.get("outcome"),
                total_rewards=step_rewards,
                duration_steps=step,
                epsilon_values={name: agents[name]["agent"].epsilon for name in agents},
            )
            print(f"  ep {ep:3d} | h1={step_rewards['hunter_1']:+7.2f}  "
                  f"h2={step_rewards['hunter_2']:+7.2f}  m={step_rewards['malware']:+7.2f}  "
                  f"ε={agents['hunter_1']['agent'].epsilon:.3f}")
            if interrupt_at is not None and ep == interrupt_at:
                print(f"[intentional interrupt at episode {ep}]")
                raise KeyboardInterrupt("phase 5 test trigger")
            if (ep + 1) % save_every_n == 0:
                save_all_agents(agents, episode=ep)
    except KeyboardInterrupt:
        print("[interrupt received — saving before exit]")
        raise
    finally:
        save_all_agents(agents)
        print("\nTraining complete.")


if __name__ == "__main__":
    run_training_loop_with_observer(num_episodes=30)