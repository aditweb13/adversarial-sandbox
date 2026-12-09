"""Role-specific hunter and malware agents built on top of DQNAgent."""

from __future__ import annotations

import numpy as np
import torch

import config
from dqn_agent import DQNAgent


# ── Action encodings — MUST match SandboxEnv.MOVE_ACTIONS exactly ─────────────
# Each role's action space is fixed at construction time to the upper bound so
# the Q-network output dimension never changes across graph topologies.
# Out-of-range move indices land on the "invalid" slot and are treated as a
# no-op + small penalty inside SandboxEnv.step().
MOVE_OFFSET = 10  # matches SandboxEnv.MOVE_ACTIONS — do not change without updating both files


class HunterAgent(DQNAgent):
    """Hunter policy — observes the graph from a local radius, cooperates via shared beliefs.

    Action map (fixed size, out-of-range slots are handled gracefully by the env):
        0 .. N-1             : move to sorted neighbour N
        MOVE_OFFSET (10)     : scan current node for infection
        MOVE_OFFSET + 1 (11) : neutralize (only useful if on same node as malware)
        MOVE_OFFSET + 2 (12) : communicate — share last-scan result with partner

    Does NOT store a reference to SandboxEnv; it receives observations directly.
    """

    def __init__(self, name: str, obs_dim: int, device=None) -> None:
        super().__init__(obs_dim, action_dim=MOVE_OFFSET + 3, name=name, device=device)

    def shape_reward(self, raw_reward: float, info: dict) -> float:
        """Add reward shaping terms here if desired.

        Currently returns the raw reward unchanged — leave this method as a
        clear tuning hook. Example shapes to consider later:
          - tiny bonus for moving closer to the teammate (encourages cooperation)
          - tiny penalty for staying idle beyond a threshold (encourages scanning)
        """
        return raw_reward


class MalwareAgent(DQNAgent):
    """Malware policy — tries to stay hidden from hunters while infecting nodes.

    Action map (fixed size):
        0 .. N-1                  : move to sorted neighbour N
        MOVE_OFFSET (10)          : attack — degrade integrity of current / adjacent node
        MOVE_OFFSET + 1 (11)      : corrupt — disable a hunter on the same or adjacent node
    """

    def __init__(self, obs_dim: int, device=None) -> None:
        super().__init__(obs_dim, action_dim=MOVE_OFFSET + 2, name="malware", device=device)
