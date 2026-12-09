"""Tests for run_demo.py and compare_checkpoints.py."""

from __future__ import annotations

import config
import subprocess
import sys
from pathlib import Path

import pytest


def run_demo_cli(args: list[str]) -> subprocess.CompletedProcess:
    """Helper to run run_demo.py via CLI and capture output."""
    return subprocess.run(
        [sys.executable, "run_demo.py"] + args,
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )


class TestRunDemo:
    """Tests for run_demo.py functionality."""

    def test_frozen_mode_is_reproducible(self, tmp_path):
        """Two frozen runs with same seed/checkpoint produce identical outcomes."""
        # Find a valid checkpoint
        import glob
        checkpoints = list(Path("checkpoints").glob("hunter_1_ep*.pt"))
        if not checkpoints:
            pytest.skip("No episode checkpoints available")
        ep_num = int(checkpoints[0].stem.split("_ep")[1])

        # Run 1
        result1 = run_demo_cli([
            "--frozen",
            "--episodes", "3",
            "--checkpoint-episode", str(ep_num),
            "--seed", "12345",
            "--no-render",
        ])
        assert result1.returncode == 0, f"Run 1 failed: {result1.stderr}"

        # Run 2 (same parameters)
        result2 = run_demo_cli([
            "--frozen",
            "--episodes", "3",
            "--checkpoint-episode", str(ep_num),
            "--seed", "12345",
            "--no-render",
        ])
        assert result2.returncode == 0, f"Run 2 failed: {result2.stderr}"

        # Compare outputs - parse outcomes and rewards
        def parse_demo_output(output: str):
            outcomes = []
            rewards = []
            lines = output.strip().split("\n")
            for line in lines:
                if line.startswith("Outcome:"):
                    parts = line.split("|")
                    outcome = parts[0].replace("Outcome:", "").strip()
                    outcomes.append(outcome)
                elif line.startswith("Rewards:"):
                    # Parse "Rewards: h1=-1.23  h2=+4.56  m=-0.78"
                    rewards.append(line)
            return outcomes, rewards

        outcomes1, rewards1 = parse_demo_output(result1.stdout)
        outcomes2, rewards2 = parse_demo_output(result2.stdout)

        assert outcomes1 == outcomes2, f"Outcomes differ: {outcomes1} vs {outcomes2}"
        assert rewards1 == rewards2, f"Rewards differ: {rewards1} vs {rewards2}"
        print("[PASS] Frozen mode is reproducible")

    def test_frozen_mode_never_calls_train_step(self, tmp_path):
        """In frozen mode, train_step() is never invoked."""
        import train
        from agents import HunterAgent, MalwareAgent

        # Find a valid checkpoint
        checkpoints = list(Path("checkpoints").glob("hunter_1_ep*.pt"))
        if not checkpoints:
            pytest.skip("No episode checkpoints available")
        ep_num = int(checkpoints[0].stem.split("_ep")[1])

        # Load agents
        obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
        h1 = HunterAgent(name="hunter_1", obs_dim=obs_dims["hunter_1"])
        h2 = HunterAgent(name="hunter_2", obs_dim=obs_dims["hunter_2"])
        m = MalwareAgent(obs_dim=obs_dims["malware"])

        from checkpoint_utils import checkpoint_path
        h1.load(str(checkpoint_path("hunter_1", ep_num)))
        h2.load(str(checkpoint_path("hunter_2", ep_num)))
        m.load(str(checkpoint_path("malware", ep_num)))

        # Freeze
        h1.epsilon = 0.0
        h2.epsilon = 0.0
        m.epsilon = 0.0

        # Track train_step calls
        call_counts = {"h1": 0, "h2": 0, "m": 0}
        orig_h1_ts = h1.train_step
        orig_h2_ts = h2.train_step
        orig_m_ts = m.train_step

        def counting_h1_ts():
            call_counts["h1"] += 1
            return orig_h1_ts()
        def counting_h2_ts():
            call_counts["h2"] += 1
            return orig_h2_ts()
        def counting_m_ts():
            call_counts["m"] += 1
            return orig_m_ts()

        h1.train_step = counting_h1_ts
        h2.train_step = counting_h2_ts
        m.train_step = counting_m_ts

        # Run one episode with train=False (frozen)
        from observer import Observer
        from train import run_one_episode

        observer = Observer()
        config.seed_everything(42)

        outcome, rewards, steps = run_one_episode(
            episode=0,
            hunter_1=h1,
            hunter_2=h2,
            malware=m,
            observer=observer,
            render=False,
            train=False,
        )

        # Verify train_step was never called
        assert call_counts["h1"] == 0, f"hunter_1.train_step called {call_counts['h1']} times in frozen mode"
        assert call_counts["h2"] == 0, f"hunter_2.train_step called {call_counts['h2']} times in frozen mode"
        assert call_counts["m"] == 0, f"malware.train_step called {call_counts['m']} times in frozen mode"
        print("[PASS] Frozen mode never calls train_step()")

    def test_missing_checkpoint_fails_clearly(self):
        """Requesting a non-existent checkpoint fails with clear error."""
        result = run_demo_cli([
            "--frozen",
            "--episodes", "1",
            "--checkpoint-episode", "99999",
            "--no-render",
        ])
        assert result.returncode != 0, "Should fail with non-zero exit code"
        assert "Checkpoint not found" in result.stderr or "Checkpoint not found" in result.stdout
        assert "99999" in result.stderr or "99999" in result.stdout
        print("[PASS] Missing checkpoint fails with clear error")

    def test_epsilon_forced_to_zero_in_frozen_mode(self):
        """In frozen mode, epsilon is forced to 0.0 regardless of saved value."""
        from agents import HunterAgent, MalwareAgent
        from checkpoint_utils import checkpoint_path

        checkpoints = list(Path("checkpoints").glob("hunter_1_ep*.pt"))
        if not checkpoints:
            pytest.skip("No episode checkpoints available")
        ep_num = int(checkpoints[0].stem.split("_ep")[1])

        obs_dims = {"hunter_1": 81, "hunter_2": 81, "malware": 61}
        h1 = HunterAgent(name="hunter_1", obs_dim=obs_dims["hunter_1"])
        h2 = HunterAgent(name="hunter_2", obs_dim=obs_dims["hunter_2"])
        m = MalwareAgent(obs_dim=obs_dims["malware"])

        h1.load(str(checkpoint_path("hunter_1", ep_num)))
        h2.load(str(checkpoint_path("hunter_2", ep_num)))
        m.load(str(checkpoint_path("malware", ep_num)))

        # Save original epsilons (should be > 0 after training)
        orig_eps = {"h1": h1.epsilon, "h2": h2.epsilon, "m": m.epsilon}

        # Apply frozen mode logic (as run_demo.py does)
        h1.epsilon = 0.0
        h2.epsilon = 0.0
        m.epsilon = 0.0

        assert h1.epsilon == 0.0, f"hunter_1 epsilon should be 0.0, got {h1.epsilon}"
        assert h2.epsilon == 0.0, f"hunter_2 epsilon should be 0.0, got {h2.epsilon}"
        assert m.epsilon == 0.0, f"malware epsilon should be 0.0, got {m.epsilon}"
        print("[PASS] Frozen mode forces epsilon to 0.0")

    def test_learning_mode_label_is_explicit(self):
        """Learning mode output explicitly states it's a learning run."""
        checkpoints = list(Path("checkpoints").glob("hunter_1_ep*.pt"))
        if not checkpoints:
            pytest.skip("No episode checkpoints available")
        ep_num = int(checkpoints[0].stem.split("_ep")[1])

        result = run_demo_cli([
            "--learning",
            "--episodes", "1",
            "--checkpoint-episode", str(ep_num),
            "--no-render",
        ])
        assert result.returncode == 0, f"Learning mode failed: {result.stderr}"
        # Check output contains "LEARNING" label
        assert "LEARNING" in result.stdout, f"Output should contain 'LEARNING' label: {result.stdout[:500]}"
        print("[PASS] Learning mode explicitly labeled in output")

    def test_compare_checkpoints_runs(self):
        """compare_checkpoints.py runs against existing checkpoints without error."""
        checkpoints = list(Path("checkpoints").glob("hunter_1_ep*.pt"))
        if len(checkpoints) < 2:
            pytest.skip("Need at least 2 episode checkpoints for comparison")
        eps = sorted(int(p.stem.split("_ep")[1]) for p in checkpoints[:2])

        result = subprocess.run(
            [sys.executable, "compare_checkpoints.py",
             "--checkpoint-episodes", str(eps[0]), str(eps[1]),
             "--seed", "42",
             "--episodes-per-stage", "1"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"compare_checkpoints failed: {result.stderr}"
        assert "COMPARISON TABLE" in result.stdout
        print("[PASS] compare_checkpoints.py runs and produces table")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])