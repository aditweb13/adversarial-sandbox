"""Deployment/observation mode — load trained agents and watch them run.

This script does NOT train. It loads checkpoints and runs inference-only
episodes with full live rendering (by default). Supports frozen mode
(reproducible, no weight updates) and learning mode (continues training
while being observed).
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import config
from agents import HunterAgent, MalwareAgent
from checkpoint_utils import checkpoint_path
from observer import Observer
from train import run_one_episode

# Optional dashboard import
try:
    from dashboard import run_server
    DASHBOARD_AVAILABLE = True
except ImportError:
    DASHBOARD_AVAILABLE = False
    run_server = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run trained agents in demo/observation mode",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--frozen",
        action="store_true",
        default=True,
        help="Frozen mode: epsilon=0.0, no train_step() calls (default)",
    )
    mode_group.add_argument(
        "--learning",
        action="store_true",
        help="Learning mode: continue calling train_step(), epsilon continues decay",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to run and render",
    )
    parser.add_argument(
        "--checkpoint-episode",
        type=int,
        default=None,
        help="Load episode-stamped snapshot (e.g., 500 for _ep00500.pt) instead of latest",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed for this demo run",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip live rendering, print text output only",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Enable web dashboard on port " + str(config.DASHBOARD_PORT),
    )

    return parser.parse_args()


def load_agents(checkpoint_episode: int | None) -> tuple[HunterAgent, HunterAgent, MalwareAgent]:
    """Load three agents from checkpoints.

    Args:
        checkpoint_episode: If None, load latest. If int, load that episode's snapshot.

    Returns:
        (hunter_1, hunter_2, malware)

    Raises:
        FileNotFoundError: If any required checkpoint file is missing.
    """
    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}

    # Check all three exist before loading any (fail fast with clear message)
    for name in ("hunter_1", "hunter_2", "malware"):
        path = checkpoint_path(name, checkpoint_episode)
        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}\n"
                f"Run training first to generate checkpoints, or specify a different --checkpoint-episode."
            )

    # Now load
    if checkpoint_episode is None:
        print(f"[demo] Loading LATEST checkpoints from {checkpoint_path('hunter_1').parent}")
    else:
        print(f"[demo] Loading checkpoints for episode {checkpoint_episode} from {checkpoint_path('hunter_1', checkpoint_episode).parent}")

    h1 = HunterAgent(name="hunter_1", obs_dim=obs_dims["hunter_1"])
    h2 = HunterAgent(name="hunter_2", obs_dim=obs_dims["hunter_2"])
    m = MalwareAgent(obs_dim=obs_dims["malware"])

    h1.load(str(checkpoint_path("hunter_1", checkpoint_episode)))
    h2.load(str(checkpoint_path("hunter_2", checkpoint_episode)))
    m.load(str(checkpoint_path("malware", checkpoint_episode)))

    return h1, h2, m


def main() -> int:
    args = parse_args()

    # Start dashboard if requested
    dashboard_thread = None
    if args.dashboard:
        if not DASHBOARD_AVAILABLE:
            print("WARNING: dashboard requested but not available (Flask not installed?)")
        else:
            dashboard_thread = threading.Thread(target=run_server, daemon=True)
            dashboard_thread.start()
            print(f"Dashboard running at http://localhost:{config.DASHBOARD_PORT}")

    # Resolve mode
    frozen = not args.learning
    mode_str = "FROZEN (inference-only)" if frozen else "LEARNING (continues training)"

    # Print resolved configuration
    print("=" * 60)
    print("DEMO CONFIGURATION")
    print("=" * 60)
    print(f"Mode:              {mode_str}")
    print(f"Episodes:          {args.episodes}")
    print(f"Checkpoint stage:  {'latest' if args.checkpoint_episode is None else f'ep{args.checkpoint_episode:05d}'}")
    print(f"Seed:              {args.seed}")
    print(f"Live rendering:    {'OFF' if args.no_render else 'ON'}")
    print(f"Dashboard:         {'ON' if args.dashboard else 'OFF'}")
    print("=" * 60)

    # Seed for reproducibility
    config.seed_everything(args.seed)

    # Load agents
    try:
        h1, h2, m = load_agents(args.checkpoint_episode)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    # Frozen mode: force epsilon to 0.0 (overrides loaded value)
    if frozen:
        h1.epsilon = 0.0
        h2.epsilon = 0.0
        m.epsilon = 0.0
        print("[demo] Frozen mode: epsilon forced to 0.0 for all agents")

    # Observer (for logging, even in demo mode)
    observer = Observer()

    # Run episodes
    outcomes = {"neutralized": 0, "corrupted": 0, "timeout": 0}
    all_rewards = []

    dashboard_mode = "frozen" if frozen else "learning"

    for ep in range(args.episodes):
        print(f"\n--- Episode {ep + 1}/{args.episodes} ---")

        outcome, rewards, steps = run_one_episode(
            episode=ep,
            hunter_1=h1,
            hunter_2=h2,
            malware=m,
            observer=observer,
            render=not args.no_render,
            train=not frozen,  # frozen=False means train=True (learning mode)
            dashboard_mode=dashboard_mode if args.dashboard else "idle",
        )

        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        all_rewards.append(rewards)

        print(f"Outcome: {outcome} | Steps: {steps}")
        print(f"Rewards: h1={rewards['hunter_1']:+.2f}  h2={rewards['hunter_2']:+.2f}  m={rewards['malware']:+.2f}")

    # Summary
    print("\n" + "=" * 60)
    print(f"DEMO SUMMARY ({mode_str})")
    print("=" * 60)
    print(f"Episodes run: {args.episodes}")
    for outcome in ("neutralized", "corrupted", "timeout"):
        count = outcomes.get(outcome, 0)
        pct = 100.0 * count / args.episodes if args.episodes > 0 else 0.0
        print(f"  {outcome:12s}: {count} ({pct:.1f}%)")

    # Average rewards
    if all_rewards:
        avg_h1 = sum(r["hunter_1"] for r in all_rewards) / len(all_rewards)
        avg_h2 = sum(r["hunter_2"] for r in all_rewards) / len(all_rewards)
        avg_m = sum(r["malware"] for r in all_rewards) / len(all_rewards)
        print(f"\nAverage rewards: h1={avg_h1:+.2f}  h2={avg_h2:+.2f}  m={avg_m:+.2f}")

    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())