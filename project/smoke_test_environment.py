"""Smoke test for SandboxEnv — run with python smoke_test_environment.py.

Manually runs 20 steps with random actions and prints positions, rewards, and
the final outcome so the mechanics can be eyeballed before Phase 2.
"""

from __future__ import annotations

import random

from environment import SandboxEnv


def main() -> None:
    env = SandboxEnv(num_nodes=10, connectivity=0.3, max_steps=50)
    obs = env.reset()

    print(f"Nodes : {env.num_nodes}   Edges : {env.graph.number_of_edges()}")
    print(f"h1={obs['hunter_1'].argmax()}  h2={obs['hunter_2'].argmax()}  m={obs['malware'].argmax()}")
    print()
    print(f"{'step':>5s} | {'h1':>3s} {'h2':>3s} {'m':>3s} | {'r_h1':>7s} {'r_h2':>7s} {'r_m':>7s} | outcome")
    print("-" * 80)

    for step in range(env.max_steps):
        actions = {
            "hunter_1": random.randint(0, env.MOVE_ACTIONS + 2),
            "hunter_2": random.randint(0, env.MOVE_ACTIONS + 2),
            "malware": random.randint(0, env.MOVE_ACTIONS + 1),
        }
        obs, rewards, done, info = env.step(actions)
        h1 = env.agent_positions["hunter_1"]
        h2 = env.agent_positions["hunter_2"]
        m = env.agent_positions["malware"]
        print(
            f"{step + 1:>5d} | {h1:>3d} {h2:>3d} {m:>3d} | "
            f"{rewards['hunter_1']:>7.2f} {rewards['hunter_2']:>7.2f} {rewards['malware']:>7.2f} | "
            f"{info['outcome'] or '-'}"
        )
        if done:
            print(f"\nOutcome : {info['outcome']}  detection_step={info['detection_step']}  corruption_count={info['corruption_count']}")
            break
    else:
        print("\nOutcome : timeout")


if __name__ == "__main__":
    main()
