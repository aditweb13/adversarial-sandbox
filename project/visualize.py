"""Visualization utilities for MARL sandbox.

Two distinct jobs:
1. Live rendering of a running episode (render_live, reset_live_view)
2. Post-run aggregate charts from observer logs (plot_learning_curves)

No mutation of environment, agents, or logs — read/render only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for chart generation
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
import pandas as pd


# ── Module-level state for live rendering (cached per episode) ──────────────────
_live_fig: Optional[plt.Figure] = None
_live_ax: Optional[plt.Axes] = None
_live_pos: Optional[Dict[int, np.ndarray]] = None  # cached spring layout
_live_graph: Optional[nx.Graph] = None


def reset_live_view() -> None:
    """Reset the live-rendering state for a new episode.

    Clears the cached figure/axes/layout so the next render_live() call
    starts fresh. Call once at the start of each episode.
    """
    global _live_fig, _live_ax, _live_pos, _live_graph

    if _live_fig is not None:
        plt.close(_live_fig)

    _live_fig = None
    _live_ax = None
    _live_pos = None
    _live_graph = None


def _get_or_compute_layout(graph: nx.Graph) -> Dict[int, np.ndarray]:
    """Return cached spring layout for this graph, or compute and cache it."""
    global _live_pos, _live_graph

    # Check if graph identity matches cached graph
    if _live_graph is graph and _live_pos is not None:
        return _live_pos

    # New graph or first call — compute layout
    _live_graph = graph
    _live_pos = nx.spring_layout(graph, seed=42, k=0.5, iterations=50)
    return _live_pos


def _get_integrity_colors(graph: nx.Graph, node_states: Optional[Dict[int, Any]] = None) -> list:
    """Map node integrity to a green→red colormap."""
    if node_states is not None:
        integrities = [node_states[n].integrity for n in sorted(graph.nodes())]
    else:
        # Fallback: try to read from graph nodes
        integrities = [graph.nodes[n].get("state", type("obj", (object,), {"integrity": 1.0})()).integrity
                       for n in sorted(graph.nodes())]
    # Normalize to [0, 1] and map to RdYlGn (red=low, green=high)
    cmap = cm.get_cmap("RdYlGn")
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    return [cmap(norm(v)) for v in integrities]


def render_live(
    graph: nx.Graph,
    agent_positions: Dict[str, int],
    step: int,
    ax: Optional[plt.Axes] = None,
    node_states: Optional[Dict[int, Any]] = None,
) -> None:
    """Live-render the current graph + agent positions.

    Uses a cached figure/axes/layout across calls to avoid leaking figures.
    Nodes colored by integrity (green=healthy → red=destroyed).
    Agents marked with distinct shapes/colors:
        hunter_1: blue triangle up
        hunter_2: cyan triangle down
        malware:  red star
    Step number shown in title.

    Args:
        graph: SandboxEnv graph with node states attached
        agent_positions: dict with keys "hunter_1", "hunter_2", "malware"
        step: current step number within episode
        ax: optional external axes (if provided, we don't manage figure lifecycle)
    """
    global _live_fig, _live_ax

    # Use external axes or create/manage our own
    external_ax = ax is not None
    if not external_ax:
        if _live_fig is None:
            plt.ion()
            _live_fig, _live_ax = plt.subplots(figsize=(8, 8))
        ax = _live_ax
    else:
        # Using external axes — don't manage figure lifecycle
        pass

    ax.clear()

    # Get or compute layout (cached per graph instance)
    pos = _get_or_compute_layout(graph)

    # Node colors by integrity
    node_colors = _get_integrity_colors(graph, node_states)

    # Draw edges
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.3, edge_color="gray", width=0.8)

    # Draw nodes
    nx.draw_networkx_nodes(
        graph, pos, ax=ax,
        node_color=node_colors,
        node_size=300,
        edgecolors="black",
        linewidths=0.5,
    )

    # Node labels (node index)
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_color="black")

    # Agent markers (distinct shapes + colors)
    agent_specs = {
        "hunter_1": {"marker": "^", "color": "blue", "size": 200, "label": "Hunter 1"},
        "hunter_2": {"marker": "v", "color": "cyan", "size": 200, "label": "Hunter 2"},
        "malware":  {"marker": "*", "color": "red", "size": 300, "label": "Malware"},
    }

    for agent_name, spec in agent_specs.items():
        node_idx = agent_positions[agent_name]
        x, y = pos[node_idx]
        ax.scatter(
            x, y,
            marker=spec["marker"],
            color=spec["color"],
            s=spec["size"],
            edgecolors="white",
            linewidths=1.5,
            zorder=10,
            label=spec["label"],
        )

    ax.set_title(f"Step {step}", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_axis_off()

    if not external_ax:
        _live_fig.canvas.draw()
        _live_fig.canvas.flush_events()
        plt.pause(0.001)


# ── Post-run charts ─────────────────────────────────────────────────────────────

def _read_episodes_log(path: str) -> pd.DataFrame:
    """Read episodes.jsonl into a DataFrame with proper types."""
    if not os.path.exists(path):
        return pd.DataFrame()

    with open(path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    if not lines:
        return pd.DataFrame()

    df = pd.DataFrame(lines)

    # Normalize nested dicts
    if "total_rewards" in df.columns:
        reward_df = pd.json_normalize(df["total_rewards"])
        reward_df.columns = [f"reward_{c}" for c in reward_df.columns]
        df = pd.concat([df.drop(columns=["total_rewards"]), reward_df], axis=1)

    if "epsilon_values" in df.columns:
        eps_df = pd.json_normalize(df["epsilon_values"])
        eps_df.columns = [f"eps_{c}" for c in eps_df.columns]
        df = pd.concat([df.drop(columns=["epsilon_values"]), eps_df], axis=1)

    # Ensure numeric types
    for col in df.columns:
        if col not in ("outcome",):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _rolling_avg(series: pd.Series, window: int) -> pd.Series:
    """Rolling average with window clipped to available data."""
    w = min(window, max(1, len(series)))
    return series.rolling(window=w, min_periods=1).mean()


def plot_learning_curves(
    episodes_log_path: str = "logs/episodes.jsonl",
    output_dir: str = "logs/charts",
) -> None:
    """Generate and save aggregate learning charts from episodes.jsonl.

    Produces four PNG files in output_dir:
        1. reward_per_episode.png
        2. detection_time_trend.png
        3. corruption_count_trend.png
        4. epsilon_decay.png

    Also prints a text summary to stdout.
    """
    df = _read_episodes_log(episodes_log_path)

    if df.empty:
        print("No episodes found — skipping chart generation.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Determine rolling window (clip to available data)
    n_eps = len(df)
    rw = min(50, max(1, n_eps))

    # ── 1. Reward per episode ──
    fig, ax = plt.subplots(figsize=(10, 5))
    for agent in ("hunter_1", "hunter_2", "malware"):
        col = f"reward_{agent}"
        if col in df.columns:
            raw = df[col]
            roll = _rolling_avg(raw, rw)
            ax.plot(df["episode"], raw, alpha=0.2, linewidth=0.8, label=f"{agent} (raw)")
            ax.plot(df["episode"], roll, alpha=0.9, linewidth=1.5, label=f"{agent} (avg)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Reward per Episode (raw + rolling avg)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "reward_per_episode.png", dpi=150)
    plt.close(fig)

    # ── 2. Detection time trend (only neutralized episodes) ──
    fig, ax = plt.subplots(figsize=(10, 5))
    neut = df[df["outcome"] == "neutralized"]
    if not neut.empty:
        ax.scatter(neut["episode"], neut["duration_steps"], alpha=0.4, s=20, label="neutralized")
        roll = _rolling_avg(neut["duration_steps"], rw)
        ax.plot(neut["episode"], roll, color="red", linewidth=2, label=f"rolling avg (w={rw})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps to Detection")
    ax.set_title("Detection Time (neutralized episodes only)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "detection_time_trend.png", dpi=150)
    plt.close(fig)

    # ── 3. Corruption count trend ──
    fig, ax = plt.subplots(figsize=(10, 5))
    # Binary: 1 if corrupted else 0 per episode
    df["is_corrupted"] = (df["outcome"] == "corrupted").astype(int)
    roll_frac = _rolling_avg(df["is_corrupted"], rw)
    ax.plot(df["episode"], roll_frac, color="orange", linewidth=2, label=f"corruption rate (w={rw})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Corruption Rate (rolling)")
    ax.set_title("Corruption Frequency Over Time")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "corruption_count_trend.png", dpi=150)
    plt.close(fig)

    # ── 4. Epsilon decay ──
    fig, ax = plt.subplots(figsize=(10, 5))
    for agent in ("hunter_1", "hunter_2", "malware"):
        col = f"eps_{agent}"
        if col in df.columns:
            ax.plot(df["episode"], df[col], label=f"eps_{agent}", linewidth=1.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Epsilon Decay per Agent")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "epsilon_decay.png", dpi=150)
    plt.close(fig)

    # ── Text summary ──
    print("\n=== Learning Curves Summary ===")
    print(f"Total episodes logged: {n_eps}")
    outcome_counts = df["outcome"].value_counts()
    for outcome, count in outcome_counts.items():
        pct = 100 * count / n_eps
        print(f"  {outcome}: {count} ({pct:.1f}%)")

    # Rolling average reward (last window)
    print("\nFinal rolling-average rewards (window={}):".format(rw))
    for agent in ("hunter_1", "hunter_2", "malware"):
        col = f"reward_{agent}"
        if col in df.columns:
            roll = _rolling_avg(df[col], rw)
            print(f"  {agent}: {roll.iloc[-1]:.3f}")
    print()


# ── Minimal test script ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from train_phase4_test import load_or_init_all

    # Load agents (weights from Phase 4 checkpoints, or fresh)
    obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
    agents = load_or_init_all(["hunter_1", "hunter_2", "malware"], obs_dims)

    env = __import__("environment", fromlist=["SandboxEnv"]).SandboxEnv(
        num_nodes=20, max_steps=200
    )

    # One episode with live rendering
    print("Running live-render test episode...")
    reset_live_view()
    obs = env.reset()
    done = False
    step = 0
    while not done and step < env.max_steps + 5:
        actions = {
            name: agents[name]["agent"].select_action(obs[agent_config[name]["id"]])
            for name in agents
        }
        new_obs, rewards, done, info = env.step(actions)
        render_live(env.graph, env.agent_positions, step)
        obs = new_obs
        step += 1

    print(f"Episode finished: outcome={info.get('outcome')}, steps={step}")

    # Generate charts from existing logs
    print("Generating learning curves...")
    plot_learning_curves()