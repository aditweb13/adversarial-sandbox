"""Project configuration — hyperparameters, device, graph settings, seeding."""

import random
import numpy as np
import torch

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    """Seed Python ``random``, NumPy, and PyTorch for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cpu")

# ── Graph / environment ───────────────────────────────────────────────────────
NUM_NODES = 20
GRAPH_CONNECTIVITY = 0.15
MAX_STEPS_PER_EPISODE = 200

# ── Training hyperparameters ──────────────────────────────────────────────────
NUM_EPISODES = 5000
LEARNING_RATE = 1e-3
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 2000
REPLAY_BUFFER_SIZE = 50_000
BATCH_SIZE = 64
TARGET_NETWORK_SYNC_EVERY = 500
HIDDEN_LAYER_SIZES = [128, 128]

# ── Checkpointing & rendering ─────────────────────────────────────────────────
SAVE_CHECKPOINT_EVERY = 50            # episodes
LIVE_RENDER_EVERY_N_EPISODES = 100    # episodes

# ── Demo / deployment ─────────────────────────────────────────────────────────
DEMO_EPSILON = 0.0
DEMO_FROZEN_BY_DEFAULT = True
DEMO_RENDER_EVERY_STEP = True

# ── Dashboard ──────────────────────────────────────────────────────────────────
DASHBOARD_PORT = 8050
DASHBOARD_POLL_MS = 1000
DASHBOARD_DEFAULT_EPISODES = 100
DASHBOARD_MAX_EPISODES = 10000
