"""Passive observation logger — never influences training outcomes, only records them.

Logs two JSON Lines files:
- steps.jsonl: one line per step, across all episodes
- episodes.jsonl: one line per episode (summary)

Logs append-only and are never truncated/overwritten at startup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


class Observer:
    """Passive JSON Lines logger for MARL sandbox experiments.

    Writes to `logs/steps.jsonl` and `logs/episodes.jsonl` in append-only mode.
    Never influences training outcomes (no return values, no side effects).
    """

    def __init__(
        self,
        steps_log_path: str = "logs/steps.jsonl",
        episodes_log_path: str = "logs/episodes.jsonl",
    ) -> None:
        self.steps_log_path = steps_log_path
        self.episodes_log_path = episodes_log_path

    @staticmethod
    def _obs_summary(observations: Dict[str, Any]) -> Dict[str, Any]:
        """Extract minimal position info from observation dict (no full vectors)."""
        summary: Dict[str, Any] = {}
        for agent_id, obs in observations.items():
            if isinstance(obs, (list, tuple)):
                # One-hot or plain list: find max index as position proxy.
                try:
                    pos_idx = int(max(range(len(obs)), key=lambda i: obs[i]))
                    summary[agent_id] = {"position": pos_idx}
                except Exception:
                    summary[agent_id] = {"obs_type": type(obs).__name__}
            elif hasattr(obs, "argmax"):
                # NumPy-like array.
                try:
                    pos_idx = int(obs.argmax())
                    summary[agent_id] = {"position": pos_idx}
                except Exception:
                    summary[agent_id] = {"obs_type": type(obs).__name__}
            else:
                summary[agent_id] = {"obs_type": type(obs).__name__}
        return summary

    def log_step(
        self,
        episode: int,
        step: int,
        observations: Dict[str, Any],
        actions: Dict[str, int],
        rewards: Dict[str, float],
        info: Dict[str, Any],
    ) -> None:
        """Write one step's data to steps.jsonl.

        Args:
            episode: episode number (0-indexed)
            step: step number within episode
            observations: dict of agent_id → observation array
            actions: dict of agent_id → action taken
            rewards: dict of agent_id → reward received
            info: env info dict (outcome, detection_step, corruption_count)

        Note: Full observation vectors are NOT logged (too large for per-step
        records over thousands of episodes). Only positions are summarized.
        """
        log_entry = {
            "episode": episode,
            "step": step,
            "actions": actions,
            "rewards": rewards,
            "info": info,
            "observations_summary": self._obs_summary(observations),
        }

        with open(self.steps_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            f.flush()  # Ensure writes survive crashes (R3.2 reliability)

    def log_episode_summary(
        self,
        episode: int,
        outcome: str | None,
        total_rewards: Dict[str, float],
        duration_steps: int,
        epsilon_values: Dict[str, float],
    ) -> None:
        """Write one episode's summary to episodes.jsonl."""
        log_entry = {
            "episode": episode,
            "outcome": outcome,
            "total_rewards": total_rewards,
            "duration_steps": duration_steps,
            "epsilon_values": epsilon_values,
        }

        with open(self.episodes_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            f.flush()  # Ensure writes survive crashes (R3.2 reliability)