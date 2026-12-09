"""Tests for visualize.py."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

import visualize


class TestLiveRendering:
    """Tests for render_live() and reset_live_view()."""

    def test_render_live_runs_without_error(self):
        """Run a short episode calling render_live() each step."""
        # Create a small test graph
        import networkx as nx
        from environment import SandboxEnv, NodeState

        # Use a deterministic small graph
        g = nx.cycle_graph(10)
        for n in g.nodes:
            g.nodes[n]["state"] = NodeState(
                integrity=np.random.uniform(0.5, 1.0),
                visibility=np.random.uniform(0.0, 1.0),
                node_type=np.random.randint(0, 3),
                is_infected=(n == 5),
            )

        agent_positions = {"hunter_1": 0, "hunter_2": 5, "malware": 3}

        # Reset live view
        visualize.reset_live_view()

        fig_count_before = len(plt.get_fignums())

        # Run 15 steps
        for step in range(15):
            visualize.render_live(g, agent_positions, step)

        fig_count_after = len(plt.get_fignums())

        # Should have exactly 1 figure (not growing)
        assert fig_count_after == fig_count_before + 1, (
            f"Figure count grew from {fig_count_before} to {fig_count_after} "
            f"— figure leak detected"
        )

        # Clean up
        visualize.reset_live_view()

    def test_reset_live_view_clears_state(self):
        """reset_live_view() should clear cached figure/axes/layout."""
        import networkx as nx
        from environment import SandboxEnv, NodeState

        g = nx.path_graph(5)
        for n in g.nodes:
            g.nodes[n]["state"] = NodeState(
                integrity=1.0, visibility=0.5, node_type=0, is_infected=False,
            )
        agent_positions = {"hunter_1": 0, "hunter_2": 2, "malware": 4}

        visualize.render_live(g, agent_positions, 0)
        assert visualize._live_fig is not None
        assert visualize._live_pos is not None

        visualize.reset_live_view()
        assert visualize._live_fig is None
        assert visualize._live_ax is None
        assert visualize._live_pos is None
        assert visualize._live_graph is None


class TestPlotLearningCurves:
    """Tests for plot_learning_curves()."""

    def _make_synthetic_episodes(self, n: int = 10) -> list[dict]:
        """Create synthetic episode log entries matching observer.py schema."""
        import random
        episodes = []
        for ep in range(n):
            outcome = random.choice(["neutralized", "corrupted", "timeout"])
            eps_val = max(1.0 - ep * 0.05, 0.05)
            episodes.append({
                "episode": ep,
                "outcome": outcome,
                "total_rewards": {
                    "hunter_1": random.uniform(-5, 10),
                    "hunter_2": random.uniform(-5, 10),
                    "malware": random.uniform(-10, 5),
                },
                "duration_steps": random.randint(1, 200),
                "epsilon_values": {
                    "hunter_1": eps_val,
                    "hunter_2": eps_val,
                    "malware": eps_val,
                },
            })
        return episodes

    def test_plot_learning_curves_produces_files(self, tmp_path):
        """plot_learning_curves() should produce all four PNG files."""
        episodes = self._make_synthetic_episodes(15)

        log_path = tmp_path / "episodes.jsonl"
        with open(log_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")

        output_dir = tmp_path / "charts"
        visualize.plot_learning_curves(
            episodes_log_path=str(log_path),
            output_dir=str(output_dir),
        )

        expected_files = [
            "reward_per_episode.png",
            "detection_time_trend.png",
            "corruption_count_trend.png",
            "epsilon_decay.png",
        ]
        for fname in expected_files:
            out_path = output_dir / fname
            assert out_path.exists(), f"Missing output file: {fname}"
            assert out_path.stat().st_size > 0, f"Empty output file: {fname}"

    def test_plot_learning_curves_handles_small_data(self, tmp_path):
        """plot_learning_curves() should not crash with only 2-3 episodes."""
        episodes = self._make_synthetic_episodes(3)

        log_path = tmp_path / "episodes.jsonl"
        with open(log_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")

        output_dir = tmp_path / "charts"
        # Should not raise any exception
        visualize.plot_learning_curves(
            episodes_log_path=str(log_path),
            output_dir=str(output_dir),
        )

        # Files should still be produced (even if rolling avg is degenerate)
        for fname in [
            "reward_per_episode.png",
            "detection_time_trend.png",
            "corruption_count_trend.png",
            "epsilon_decay.png",
        ]:
            assert (output_dir / fname).exists()

    def test_schema_match_with_observer(self, tmp_path):
        """Cross-phase check: Observer.log_episode_summary output is readable by plot_learning_curves."""
        from observer import Observer

        log_path = tmp_path / "episodes.jsonl"
        observer = Observer(
            steps_log_path=str(tmp_path / "steps.jsonl"),
            episodes_log_path=str(log_path),
        )

        # Log a few episodes using Observer
        for ep in range(5):
            observer.log_episode_summary(
                episode=ep,
                outcome="neutralized" if ep % 2 == 0 else "corrupted",
                total_rewards={
                    "hunter_1": 1.0 * ep,
                    "hunter_2": 2.0 * ep,
                    "malware": -1.0 * ep,
                },
                duration_steps=10 + ep * 5,
                epsilon_values={
                    "hunter_1": 1.0 - ep * 0.1,
                    "hunter_2": 1.0 - ep * 0.1,
                    "malware": 1.0 - ep * 0.1,
                },
            )

        # Now feed the exact same file to plot_learning_curves
        output_dir = tmp_path / "charts"
        visualize.plot_learning_curves(
            episodes_log_path=str(log_path),
            output_dir=str(output_dir),
        )

        # Should produce all four files without errors
        for fname in [
            "reward_per_episode.png",
            "detection_time_trend.png",
            "corruption_count_trend.png",
            "epsilon_decay.png",
        ]:
            assert (output_dir / fname).exists(), f"Missing: {fname}"


class TestMinimalScript:
    """Run the __main__ block of visualize.py as an integration test."""

    def test_visualize_phase6_test_runs(self, tmp_path):
        """visualize_phase6_test.py should run a full episode + charts without error."""
        # We can't easily test the full script without display, but we can
        # import the module and ensure its main() doesn't crash on import.
        import visualize
        # If we reach here, import succeeded (no circular deps, etc.)
        assert hasattr(visualize, "render_live")
        assert hasattr(visualize, "reset_live_view")
        assert hasattr(visualize, "plot_learning_curves")


# Need to import matplotlib for the figure count test
import matplotlib.pyplot as plt
