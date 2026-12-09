# ARCHITECTURE.md — Technical Architecture
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent
*Updated to reflect Phases 0-9 implementation (all complete)*

## 1. Overview

```
project/
├── config.py          # All hyperparameters and world settings
├── environment.py      # SandboxEnv: graph, state, step(), reset(), get_observation()
├── dqn_agent.py        # Generic PyTorch DQN brain (shared architecture, separate weights)
├── agents.py           # HunterAgent, MalwareAgent (role-specific wrappers over dqn_agent.py)
├── observer.py          # Passive logger — no feedback path into any agent
├── visualize.py        # Live graph rendering + post-run learning-curve charts
├── train.py            # Main loop: episodes, save/load, calls observer + visualizer
├── run_demo.py          # Inference-only mode: loads checkpoints, renders live, no learning (unless --learning)
├── dashboard.py         # Local Flask dashboard, live state/metrics, frozen/learning demo controls
├── episode_report.py    # Bounded PDF episode outcome and reward analysis
├── compare_checkpoints.py # Compare behavior across checkpoint stages on identical seeds
├── checkpoint_utils.py  # Shared checkpoint path utility
├── isolation_check.py   # Static AST scan confirming no forbidden imports in agent code
├── checkpoints/        # Saved model weights per agent, persisted across runs
└── logs/               # Structured step/episode logs written by observer.py
```

## 2. Component Responsibilities

### 2.1 `environment.py` — SandboxEnv
The **only** component that owns ground truth. Holds:
- `self.graph`: a `networkx.Graph` of nodes with state (`integrity`, `visibility`, `node_type`, `is_infected`).
- `self.agent_positions`: dict mapping agent_id → current node.
- `self.agent_status`: dict of agent-specific transient state (e.g. `corrupted_for` countdown for hunters).

Public interface:
- `reset() -> observations`
- `step(actions: dict) -> (observations, rewards, done, info)`
- `get_observation(agent_id) -> np.ndarray` — enforces asymmetric visibility.

No other module is allowed to mutate graph state directly. All mutation goes through `step()`.

### 2.2 `dqn_agent.py` — Generic DQN Brain
A reusable DQN implementation, instantiated three separate times with **independent weights** (hunters and malware do not share parameters):
- `QNetwork(nn.Module)`: MLP, obs_dim → hidden → action_dim.
- `ReplayBuffer`: fixed-size circular buffer of transitions (list-based to avoid numpy object dtype).
- `DQNAgent`: wraps network + target network + buffer; exposes `select_action()`, `store_transition()`, `train_step()`, `save()`, `load()`.

This module has **zero knowledge** of hunters, malware, or the sandbox — it's a pure RL utility, reusable in other projects.

### 2.3 `agents.py` — Role Specialization
- `HunterAgent(DQNAgent)`: defines hunter's action space (`move`, `scan`, `neutralize`, `communicate`) and any hunter-specific reward shaping beyond what `environment.py` returns.
- `MalwareAgent(DQNAgent)`: defines malware's action space (`move`, `attack`, `corrupt`) and reward shaping for evasion/survival.

Both classes receive **only** the observation vector each step — never a reference to `SandboxEnv` itself.

### 2.4 `observer.py` — Passive Logger
Two methods, write-only, no return value consumed by training logic:
- `log_step(episode, step, agent_id, obs, action, reward, info)`
- `log_episode_summary(episode, outcome, total_rewards, duration)`

Writes JSON Lines to `logs/`. Verified passive by a test: disable `observer.py` entirely and confirm training metrics are statistically unchanged.

### 2.5 `visualize.py` — Observation Layer
- `render_live(graph, agent_positions, step)`: matplotlib/networkx frame, called during a running episode. Uses cached spring layout to prevent node jumping. Nodes colored by integrity (green→red), agents marked with distinct shapes.
- `plot_learning_curves(log_path)`: reads `logs/`, produces reward-per-episode, steps-to-detection, and corruption-count trend charts after training.

This module only ever *reads* logs/graph state — it never mutates anything.

### 2.6 `train.py` — Orchestration
```
load_or_init_agents()
observer = Observer()
for episode in range(N_EPISODES):
    run_one_episode(episode, hunter_1, hunter_2, malware, observer)
    decay_epsilon()
    if episode % SAVE_CHECKPOINT_EVERY == 0:
        save_all_agents(episode)
    if episode % LIVE_RENDER_EVERY_N_EPISODES == 0:
        run_one_episode(..., render=True)  # separate sample episode
save_all_agents()
print_final_summary()
visualize.plot_learning_curves()
```

### 2.7 `isolation_check.py` — Enforcement Tool
A short script using Python's `ast` module to parse `agents.py`, `dqn_agent.py`, `environment.py`, collect all `import`/`from ... import` statements, and fail (non-zero exit code) if any forbidden module appears (`os`, `sys`, `subprocess`, `socket`, `requests`, `shutil`, etc.). Run as part of test pipeline.

### 2.8 `run_demo.py` — Deployment / Observation Mode
A separate entry point from `train.py`, used once agents have been trained:
- Loads checkpoints from `checkpoints/` for all three agents.
- **Frozen mode (default)**: sets `epsilon = 0.0` on each agent and never calls `train_step()` — behavior is purely the learned policy, reproducible given the same random seed.
- **Learning mode (`--learning` flag)**: agents keep calling `train_step()` while being observed, matching the "learns from every simulation" framing, at the cost of run-to-run reproducibility.
- Calls `visualize.render_live()` every step (not throttled, unlike training's periodic sampling) so the full episode is watchable in real time.
- Supports loading a **specific** checkpoint stage (e.g. `checkpoints/hunter_1_ep0500.pt` vs. `checkpoints/hunter_1_ep5000.pt`) so early vs. late training behavior can be directly compared on an identical scenario/seed.

`train.py`, `run_demo.py`, and `dashboard.py` reuse `environment.py`,
`dqn_agent.py`, and `agents.py`; the dashboard does not duplicate agent or
environment logic.

### 2.9 Device Handling (CPU-only by default)
This project's networks (small MLPs over observation vectors in the tens to low hundreds of dimensions) do not need a GPU. `config.py` defines:
```python
DEVICE = torch.device("cpu")
```
and this is passed explicitly into `QNetwork`/`DQNAgent` construction in both `train.py` and `run_demo.py`. No code path calls `.cuda()` unconditionally.

### 2.10 `dashboard.py` — Local Interactive Dashboard

The dashboard is a presentation and control layer over the existing
environment, agents, observer, and checkpoint utilities. It binds only to
`127.0.0.1` (port 8050 by default) and runs one dashboard-controlled demo at
a time in a background thread.

**HTTP contract:**

| Route | Contract |
|---|---|
| `GET /` | Render the graph, live status, and learning-curve charts |
| `GET /state` | Read the latest published graph, positions, mode, and episode state |
| `GET /metrics` | Read aggregate series derived from `logs/episodes.jsonl` |
| `GET /control/status` | Read the dashboard demo controller status |
| `POST /control/start` | Start a bounded `frozen` or `learning` demo; accepts `{"mode": ..., "episodes": N}` |
| `POST /control/stop` | Request stopping after the current episode |
| `POST /reports/generate` | Generate and download a PDF for the latest N episode-log records; accepts `{"episodes": N}` |

The worker loads the latest checkpoints and reuses `run_one_episode()`.
Frozen mode sets epsilon to zero and disables training updates. Learning mode
performs `train_step()`, advances epsilon decay, and saves each agent's latest
checkpoint after each completed episode. Episode numbers continue after
existing log entries. The UI defaults to 100 episodes per run and enforces a
range of 1-10,000; reaching the selected limit completes the worker
automatically. A manual stop request is checked at the episode boundary, so
the current learning episode can finish and save before the worker exits.

The report control analyzes the latest selected number of append-only episode
records, creates an outcome/reward PDF, and saves it under `logs/reports/`.
It is disabled while a dashboard demo is running. The report includes outcome
counts/shares, duration summaries, per-agent reward and epsilon summaries, and
rolling 50-record charts. `episode_report.py` validates input records and bounds
work using the same 10,000-record maximum. ReportLab is declared as a dependency;
Matplotlib is already used by the project.

Episode log records currently do not store a run identifier or mode. A generated
report can therefore include multiple prior modes when its selected range
overlaps them. The neutralized outcome is also an environment-defined label:
the current terminal check uses hunter/malware co-location and does not require
the explicit neutralize action. Report percentages should not be treated as
validated success rates.

The browser polls state and controller status every second and metrics every
three seconds. Per-poller in-flight guards prevent request pileups; a failed
control poll displays a retry message. The state interval is explicitly
rendered into the page from `config.DASHBOARD_POLL_MS` (1000 ms by default).
After restarting the server, reload the browser page to discard any old
polling script. The Flask development server is for local demos, not remote
or production deployment.

## 3. Data Contracts

### 3.1 Observation vector
```
HunterObservation = [
  own_position_onehot...,
  visible_integrity_per_node...,
  visible_visibility_per_node...,
  other_hunter_position_onehot...,
  self.corrupted_for (normalized),
]
# is_infected is NEVER included here.

MalwareObservation = [
  own_position_onehot...,
  hunter_positions_within_stealth_radius...,
  own_detection_risk (derived, not ground truth hunter belief),
]
```

### 3.2 Action space (discrete integers, mapped in `agents.py`)
```
Hunter: 0..k-1 = move to neighbor k, k = scan, k+1 = neutralize, k+2 = communicate
Malware: 0..k-1 = move to neighbor k, k = attack, k+1 = corrupt
```

### 3.3 Reward/info dict returned by `step()`
```python
rewards = {"hunter_1": float, "hunter_2": float, "malware": float}
info = {
    "outcome": "neutralized" | "corrupted" | "timeout",
    "detection_step": int | None,
    "corruption_count": int,
}
```

## 4. Isolation Architecture (Cut-off from External Environment)

Three enforced layers, from innermost to outermost:

1. **Interface-level isolation**: agents receive only observation vectors (plain arrays), never object references to `SandboxEnv`. An agent literally has no handle to call anything outside its own `select_action`.
2. **Import-level isolation**: `agents.py`, `dqn_agent.py`, `environment.py` restricted to `torch`, `numpy`, and intra-project imports only — enforced by `isolation_check.py`.
3. **Process-level isolation (optional, recommended for peace of mind)**: run headless training inside a container/venv with no network access and a read-only filesystem except `checkpoints/` and `logs/`. The optional dashboard requires loopback access only.

All "attack"/"corrupt"/"infect"/"neutralize" mechanics are field mutations inside `SandboxEnv`'s own in-memory graph — never real file, process, or network operations.

## 5. Persistence Architecture

```
checkpoints/
├── hunter_1.pt
├── hunter_2.pt
└── malware.pt
```
Each file holds: Q-network state_dict, target-network state_dict, optimizer state_dict, and current epsilon value — everything needed to resume training exactly where it left off, not just the raw weights.

## 6. Extension Points (for Future Scope in PRD.md)

- Swap `dqn_agent.py` internals for PPO/MADDPG without touching `environment.py` or `observer.py`, as long as the `select_action` / `store_transition` / `train_step` interface is preserved.
- Add node types / larger graphs by extending `NodeState` and `SandboxEnv.reset()` only.