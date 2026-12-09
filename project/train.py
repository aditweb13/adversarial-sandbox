"""Full training loop orchestration — Phase 7.

Assembles environment, agents, observer, persistence, and visualization
into the real, long-running training script.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import config
from observer import Observer
from train_phase4_test import (
    CHECKPOINT_DIR,
    checkpoint_path,
    load_or_init_all,
    save_all_agents,
)

# Optional dashboard import
try:
    from dashboard import dashboard_state, run_server
    DASHBOARD_AVAILABLE = True
except ImportError:
    DASHBOARD_AVAILABLE = False
    dashboard_state = None
    run_server = None


def seed_everything(seed: int = config.SEED) -> None:
    """Seed everything for deterministic runs."""
    config.seed_everything(seed)


def run_one_episode(
    episode: int,
    hunter_1,
    hunter_2,
    malware,
    observer: Observer,
    render: bool = False,
    train: bool = True,
    dashboard_mode: str = "training",
) -> tuple[str, dict[str, float], int]:
    """Run a single episode and return (outcome, total_rewards, steps).

    This function is extracted so it can be reused for:
    - Normal training episodes (train=True)
    - Periodic rendered sample episodes (train=True)
    - Phase 8's run_demo.py (train=False for frozen mode, train=True for learning mode)

    Note: If render=True, this runs a SEPARATE sample episode with its own
    env.reset(), not a re-render of the training episode above. Running an
    extra episode purely for rendering means the render doesn't slow down
    every training step, only every Nth episode.
    """
    from environment import SandboxEnv

    if render:
        import visualize
        visualize.reset_live_view()

    env = SandboxEnv(
        num_nodes=config.NUM_NODES,
        connectivity=config.GRAPH_CONNECTIVITY,
        max_steps=config.MAX_STEPS_PER_EPISODE,
    )
    obs = env.reset()
    done = False
    total_rewards = {"hunter_1": 0.0, "hunter_2": 0.0, "malware": 0.0}
    step = 0

    while not done and step < env.max_steps + 5:
        actions = {
            "hunter_1": hunter_1.select_action(obs["hunter_1"]),
            "hunter_2": hunter_2.select_action(obs["hunter_2"]),
            "malware": malware.select_action(obs["malware"]),
        }
        next_obs, rewards, done, info = env.step(actions)

        if train:
            for agent_id, agent in [
                ("hunter_1", hunter_1),
                ("hunter_2", hunter_2),
                ("malware", malware),
            ]:
                agent.store_transition(
                    obs[agent_id], actions[agent_id], rewards[agent_id], next_obs[agent_id], done
                )
                agent.train_step()

        # Always accumulate rewards regardless of train mode
        for agent_id in ("hunter_1", "hunter_2", "malware"):
            total_rewards[agent_id] += rewards[agent_id]

        observer.log_step(episode, step, next_obs, actions, rewards, info)

        # Update dashboard state if available
        if DASHBOARD_AVAILABLE and dashboard_state:
            infected_node = None
            for n in env.graph.nodes():
                if env.node_states[n].is_infected:
                    infected_node = n
                    break
            dashboard_state.update(
                episode=episode,
                step=step,
                mode=dashboard_mode,
                graph=env.graph,
                agent_positions=env.agent_positions,
                ground_truth_infected_node=infected_node,
                node_states=env.node_states,
                outcomes={"neutralized": 0, "corrupted": 0, "timeout": 0},
                eps_history={"hunter_1": [], "hunter_2": [], "malware": []},
            )

        if render:
            import visualize
            visualize.render_live(env.graph, env.agent_positions, step)

        obs = next_obs
        step += 1

    observer.log_episode_summary(
        episode,
        info.get("outcome"),
        total_rewards,
        step,
        {
            "hunter_1": hunter_1.epsilon,
            "hunter_2": hunter_2.epsilon,
            "malware": malware.epsilon,
        },
    )
    return info.get("outcome", "unknown"), total_rewards, step


def print_final_summary(
    start_time: float,
    num_episodes: int,
    outcomes: dict[str, int],
    final_rewards: dict[str, float],
    final_epsilons: dict[str, float],
) -> None:
    """Print final training summary to stdout."""
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — FINAL SUMMARY")
    print("=" * 60)
    print(f"Total episodes:       {num_episodes}")
    print(f"Wall-clock time:      {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print()

    # Outcome breakdown
    print("Outcome breakdown:")
    for outcome in ("neutralized", "corrupted", "timeout"):
        count = outcomes.get(outcome, 0)
        pct = 100.0 * count / num_episodes if num_episodes > 0 else 0.0
        print(f"  {outcome:12s}: {count:4d} ({pct:.1f}%)")
    print()

    # Final 50-episode rolling average reward per agent
    # Note: We don't track rolling history here; just print final episode rewards
    print("Final episode rewards (last episode):")
    for agent in ("hunter_1", "hunter_2", "malware"):
        print(f"  {agent:12s}: {final_rewards.get(agent, 0.0):+.3f}")
    print()

    # Final epsilon per agent
    print("Final epsilon values:")
    for agent in ("hunter_1", "hunter_2", "malware"):
        print(f"  {agent:12s}: {final_epsilons.get(agent, 0.0):.4f}")
    print("=" * 60)


def main(num_episodes: int | None = None, enable_dashboard: bool = False) -> None:
    """Main training entry point.

    Args:
        num_episodes: Override config.NUM_EPISODES for testing (e.g., 1000).
                      If None, uses config.NUM_EPISODES.
        enable_dashboard: If True, start the web dashboard in a background thread.
    """
    # Start dashboard if requested
    dashboard_thread = None
    if enable_dashboard:
        if not DASHBOARD_AVAILABLE:
            print("WARNING: dashboard requested but not available (Flask not installed?)")
        else:
            dashboard_thread = threading.Thread(target=run_server, daemon=True)
            dashboard_thread.start()
            print(f"Dashboard running at http://localhost:{config.DASHBOARD_PORT}")

    seed_everything()

    n_episodes = num_episodes if num_episodes is not None else config.NUM_EPISODES

    print(f"Starting training for {n_episodes} episodes...")
    print(f"Graph: {config.NUM_NODES} nodes, connectivity={config.GRAPH_CONNECTIVITY}")
    print(f"Max steps/episode: {config.MAX_STEPS_PER_EPISODE}")
    print(f"Checkpoint every: {config.SAVE_CHECKPOINT_EVERY} episodes")
    print(f"Live render every: {config.LIVE_RENDER_EVERY_N_EPISODES} episodes")
    print()

    # Load or init agents
    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
    agents_dict = load_or_init_all(["hunter_1", "hunter_2", "malware"], obs_dims)

    hunter_1 = agents_dict["hunter_1"]["agent"]
    hunter_2 = agents_dict["hunter_2"]["agent"]
    malware = agents_dict["malware"]["agent"]

    observer = Observer()

    outcomes = {"neutralized": 0, "corrupted": 0, "timeout": 0}
    last_rewards = {"hunter_1": 0.0, "hunter_2": 0.0, "malware": 0.0}
    last_epsilons = {"hunter_1": 0.0, "hunter_2": 0.0, "malware": 0.0}

    start_time = time.time()

    try:
        for episode in range(n_episodes):
            # Normal training episode (no live render)
            outcome, total_rewards, steps = run_one_episode(
                episode, hunter_1, hunter_2, malware, observer, render=False,
                dashboard_mode="training" if enable_dashboard else "idle"
            )

            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            last_rewards = total_rewards
            last_epsilons = {
                "hunter_1": hunter_1.epsilon,
                "hunter_2": hunter_2.epsilon,
                "malware": malware.epsilon,
            }

            # Epsilon decay after episode
            for agent in [hunter_1, hunter_2, malware]:
                agent.decay_epsilon(episode)

            # Periodic checkpoint save
            if (episode + 1) % config.SAVE_CHECKPOINT_EVERY == 0:
                save_all_agents(agents_dict, episode=episode)

            # Periodic live-rendered sample episode
            if config.LIVE_RENDER_EVERY_N_EPISODES > 0 and (episode + 1) % config.LIVE_RENDER_EVERY_N_EPISODES == 0:
                print(f"  [Episode {episode}] Running live-render sample...")
                run_one_episode(
                    episode, hunter_1, hunter_2, malware, observer, render=True,
                    dashboard_mode="training"
                )

            # Progress log
            if (episode + 1) % 100 == 0:
                print(
                    f"  Episode {episode + 1}/{n_episodes} | "
                    f"h1={total_rewards['hunter_1']:+.2f} "
                    f"h2={total_rewards['hunter_2']:+.2f} "
                    f"m={total_rewards['malware']:+.2f} | "
                    f"eps={hunter_1.epsilon:.3f} | "
                    f"outcome={outcome}"
                )

    except KeyboardInterrupt:
        print("\n[KeyboardInterrupt received — saving before exit]")
    finally:
        save_all_agents(agents_dict)
        print_final_summary(start_time, episode + 1, outcomes, last_rewards, last_epsilons)

    # Post-training charts
    print("\nGenerating learning curves...")
    import visualize
    visualize.plot_learning_curves()


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(description="Train MARL agents")
    parser.add_argument("num_episodes", nargs="?", type=int, default=None,
                        help="Override config.NUM_EPISODES")
    parser.add_argument("--dashboard", action="store_true",
                        help="Enable web dashboard on port " + str(config.DASHBOARD_PORT))
    args = parser.parse_args()

    main(args.num_episodes, enable_dashboard=args.dashboard)