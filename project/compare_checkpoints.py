"""Checkpoint comparison helper — compare early vs. late training behavior.

Runs the same scenario (fixed seed) against multiple checkpoint stages
and prints a comparison table of outcomes, steps, and rewards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from agents import HunterAgent, MalwareAgent
from checkpoint_utils import checkpoint_path
from observer import Observer
from train import run_one_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare trained agents across checkpoint stages on identical scenarios",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint-episodes",
        type=int,
        nargs="+",
        required=True,
        help="List of checkpoint episode numbers to compare (e.g., 100 500 2000 5000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Fixed random seed for all runs (same scenario each time)",
    )
    parser.add_argument(
        "--episodes-per-stage",
        type=int,
        default=1,
        help="How many episodes to run per checkpoint stage (averaged if > 1)",
    )

    return parser.parse_args()


def run_single_stage(
    checkpoint_episode: int,
    seed: int,
    episodes: int,
) -> dict:
    """Run a checkpoint stage and return summary stats."""
    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}

    # Load agents
    h1 = HunterAgent(name="hunter_1", obs_dim=obs_dims["hunter_1"])
    h2 = HunterAgent(name="hunter_2", obs_dim=obs_dims["hunter_2"])
    m = MalwareAgent(obs_dim=obs_dims["malware"])

    h1.load(str(checkpoint_path("hunter_1", checkpoint_episode)))
    h2.load(str(checkpoint_path("hunter_2", checkpoint_episode)))
    m.load(str(checkpoint_path("malware", checkpoint_episode)))

    # Frozen mode: force epsilon to 0.0
    h1.epsilon = 0.0
    h2.epsilon = 0.0
    m.epsilon = 0.0

    observer = Observer()

    outcomes = {"neutralized": 0, "corrupted": 0, "timeout": 0}
    total_steps = 0
    total_rewards = {"hunter_1": 0.0, "hunter_2": 0.0, "malware": 0.0}

    for ep in range(episodes):
        config.seed_everything(seed)
        outcome, rewards, steps = run_one_episode(
            episode=ep,
            hunter_1=h1,
            hunter_2=h2,
            malware=m,
            observer=observer,
            render=False,
            train=False,
        )
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        total_steps += steps
        for k, v in rewards.items():
            total_rewards[k] += v

    return {
        "checkpoint": checkpoint_episode,
        "outcome": max(outcomes.items(), key=lambda x: x[1])[0],
        "outcomes": outcomes,
        "avg_steps": total_steps / episodes if episodes > 0 else 0,
        "avg_rewards": {k: v / episodes for k, v in total_rewards.items()},
    }


def main() -> int:
    args = parse_args()

    # Verify all checkpoints exist
    missing = []
    for ep in args.checkpoint_episodes:
        for name in ("hunter_1", "hunter_2", "malware"):
            if not checkpoint_path(name, ep).exists():
                missing.append(f"{name}_ep{ep:05d}.pt")

    if missing:
        print("ERROR: Missing checkpoint files:", file=sys.stderr)
        for f in missing:
            print(f"  {f}", file=sys.stderr)
        return 1

    print("=" * 90)
    print("CHECKPOINT COMPARISON")
    print("=" * 90)
    print(f"Seed:              {args.seed}")
    print(f"Episodes per stage: {args.episodes_per_stage}")
    print(f"Checkpoints:       {', '.join(f'ep{e:05d}' for e in args.checkpoint_episodes)}")
    print("=" * 90)

    results = []
    for cp_ep in sorted(args.checkpoint_episodes):
        print(f"\nRunning checkpoint ep{cp_ep:05d}...")
        result = run_single_stage(cp_ep, args.seed, args.episodes_per_stage)
        results.append(result)

    # Print comparison table
    print("\n" + "=" * 90)
    print("COMPARISON TABLE")
    print("=" * 90)
    print(f"{'Checkpoint':>12} | {'Outcome':>12} | {'Steps':>6} | {'H1 Reward':>10} | {'H2 Reward':>10} | {'Mal Reward':>10}")
    print("-" * 90)
    for r in results:
        cp_label = f"ep{r['checkpoint']:05d}"
        print(
            f"{cp_label:>12} | "
            f"{r['outcome']:>12} | "
            f"{r['avg_steps']:6.1f} | "
            f"{r['avg_rewards']['hunter_1']:>+10.2f} | "
            f"{r['avg_rewards']['hunter_2']:>+10.2f} | "
            f"{r['avg_rewards']['malware']:>+10.2f}"
        )

    # Outcome breakdown per checkpoint
    print("\nOutcome breakdown:")
    for r in results:
        oc = r["outcomes"]
        total = sum(oc.values())
        print(f"  ep{r['checkpoint']:05d}: " + ", ".join(
            f"{k}={v}({100*v/total:.0f}%)" for k, v in oc.items() if v > 0
        ))

    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())