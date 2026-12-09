"""Shared checkpoint path utilities — extracted from train_phase4_test.py."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = _PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)


def checkpoint_path(agent_name: str, episode: Optional[int] = None) -> Path:
    """Return the filesystem path for an agent checkpoint.

    If episode is None, returns the "latest" checkpoint path.
    Otherwise returns the episode-stamped snapshot path.
    """
    if episode is None:
        return CHECKPOINT_DIR / f"{agent_name}.pt"
    return CHECKPOINT_DIR / f"{agent_name}_ep{episode:05d}.pt"