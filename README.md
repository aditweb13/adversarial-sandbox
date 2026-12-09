# Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent
## Results & Current Status (as of Phase 9 completion)

### Implementation Summary
All 9 phases complete. The project implements a fully functional MARL pipeline:

- **Environment**: Graph-based sandbox (20 nodes, ER random graph) with asymmetric observations
- **Agents**: 2 independent HunterAgents + 1 MalwareAgent, each with own DQN brain
- **Training**: Persistent learning across runs, checkpointing every 50 episodes
- **Observer**: Passive JSON Lines logging (proven passive via test)
- **Visualization**: Live rendering, four aggregate charts (rewards, detection time, corruption rate, epsilon decay), and a local interactive dashboard with bounded demo runs and downloadable outcome reports
- **Demo mode**: Frozen (reproducible) and learning modes, checkpoint comparison

### Learning Performance (from Phase 7 runs)

| Metric | Result |
|--------|--------|
| **Neutralized rate** (hunters win) | ~91% |
| **Corrupted rate** (malware wins) | ~7% |
| **Timeout rate** | ~2% |
| **Avg steps to neutralize** | 2-10 steps |
| **Rolling reward (50-ep window)** | Hunters: -2.9 to -3.3, Malware: -0.2 |
| **Determinism** | ✅ Verified: same seed → identical rewards |

### Emergent Behavior Observed
- Hunters learned to systematically search the graph and coordinate via `communicate()` action
- Malware developed evasion patterns but rarely achieved long-term survival against improving hunters
- Early training (ep 1-50): random wandering, high timeouts
- Mid training (ep 50-500): hunters develop scanning strategy, detection time drops
- Late training (ep 500+): coordinated patrols, malware forced into corners

### Known Limitations
- Reward shaping needs further tuning — hunters still pay step penalties despite high detection rate
- Malware survival reward (+0.01/step) may encourage passive "freeze" behavior
- 200 episodes is minimal for convergence; 5000+ episodes recommended for full stabilization

---

An original multi-agent reinforcement learning project. Two cooperating "white-hat"
agents search a simulated sandbox for a hidden "malware" agent and attempt to
neutralize it. The malware agent tries to stay hidden and "corrupt" the hunters.
All three agents learn with Deep Q-Networks (DQN) in PyTorch, and their weights
persist across simulations so that behavior improves — and repeated mistakes
become less frequent — over many runs. An external, non-interfering observer
logs every step for analysis and visualization.

This is a **simulation**. No real malware, exploits, or code execution against
real systems is involved anywhere in this project. "Attack," "corrupt," "infect,"
and "neutralize" are all abstract mechanics defined inside a custom graph
environment that you design and control.

---

## 1. Project Goals

- Build an **original** sandbox environment (not a wrapped third-party game/library).
- Implement **three independent Deep RL agents** (2 hunters + 1 malware) that learn
  via self-play / competitive-cooperative dynamics.
- Make learning **persistent across simulations**: each agent's neural network
  weights are saved after every simulation and reloaded at the start of the next,
  so the population of agents keeps improving over time instead of restarting
  from scratch.
- Build an **external observer** that records everything (state, action, reward,
  outcome) without influencing any agent's decisions — purely for logging,
  debugging, and visualization.
- Provide **live visualization** during a simulation and **aggregate charts**
  (reward curves, detection-time trend, corruption-count trend) across many
  simulations.

---

## 2. Core Concepts & Vocabulary

| Term | Meaning in this project |
|---|---|
| **Sandbox** | A graph `G = (V, E)` of nodes representing abstract system components (files, processes, ports). Entirely custom-built, not a real OS or filesystem. |
| **Node** | A vertex in the graph with a state vector: integrity, visibility, type, occupancy, and a hidden "infected" flag. |
| **Episode / Simulation** | One run of the environment from `reset()` to a terminal condition (malware neutralized, a hunter fully corrupted, or step limit reached). |
| **Hunter agent** | One of two cooperating agents whose goal is to locate and neutralize the malware agent. |
| **Malware agent** | The adversarial agent whose goal is to avoid detection and corrupt hunters. |
| **Corruption** | An abstract status effect applied to a hunter (e.g., disabled sensing/actions for N turns). Not real code execution — just a game-state flag. |
| **Neutralization** | The hunters' winning action: successfully identifying and "disabling" the malware node. |
| **Observer** | A passive external module that logs everything but never feeds information back into any agent's policy. |
| **Persistence** | Saving each agent's network weights (and optionally replay buffer / optimizer state) to disk after a simulation, and loading them before the next, so learning compounds. |

---

## 3. High-Level Architecture

```
project/
├── config.py          # All hyperparameters and world settings in one place
├── environment.py      # The original SandboxEnv: graph, state, step(), reset()
├── dqn_agent.py        # Generic PyTorch DQN brain: network, replay buffer, target net
├── agents.py           # HunterAgent and MalwareAgent built on dqn_agent.py
├── observer.py          # Passive logger: records state/action/reward/outcome per step
├── visualize.py        # Live graph rendering + post-run learning-curve charts
├── train.py            # Main loop: runs N simulations, saves/loads weights, calls observer/visualizer
├── run_demo.py          # Loads trained checkpoints and runs inference-only (frozen) or still-learning episodes, fully rendered
├── checkpoint_utils.py  # Shared checkpoint path utilities
├── isolation_check.py   # AST-based import restriction enforcement
├── checkpoints/        # Saved model weights per agent (persisted across runs, multiple stages kept)
└── logs/               # Structured logs (JSON Lines) written by observer.py
```

### Data flow per step

```
 ┌─────────────┐       observation        ┌───────────────┐
 │ SandboxEnv   │ ───────────────────────► │ HunterAgent x2 │
 │ (graph state)│                          │ MalwareAgent x1│
 └─────┬────────┘ ◄─────────────────────── └───────────────┘
       │                  action
       │
       ▼
 reward, next_state, done
       │
       ▼
 ┌─────────────┐
 │  Observer    │  (logs everything, influences nothing)
 └─────────────┘
       │
       ▼
 ┌─────────────┐
 │ Visualizer   │  (live render + aggregate charts)
 └─────────────┘
```

---

## 4. Module-by-Module Design

### 4.1 `environment.py` — The Sandbox

**Representation.** Use `networkx.Graph` with 20 nodes (configurable). Each node carries a state vector:
- `integrity` (float, 1.0 → 0.0): damaged nodes signal something is wrong.
- `visibility` (float): how exposed the node currently is to hunters.
- `node_type` (categorical): file / process / port — gives the world texture.
- `is_infected` (bool, **hidden ground truth**): true only at the malware's current node. Hunters never see this directly.

**Observation design (asymmetric by construction):**
- **Hunters**: observe integrity, visibility, node_type within radius 2 (graph distance), other hunter's position, own corruption counter. **Never** see `is_infected`.
- **Malware**: observes hunter positions only within stealth radius 2, plus self-computed exposure risk. **Never** sees hunter corruption counters or beliefs.

**Action spaces:**

| Hunter actions | Malware actions |
|---|---|
| `move(neighbor)` | `move(neighbor)` |
| `scan()` — reveals hidden info at cost of a turn | `attack(target)` — damages integrity of current/adjacent node |
| `neutralize()` — only succeeds if malware is actually present | `corrupt(hunter)` — only succeeds if hunter is on same/adjacent node |
| `communicate()` — share belief state with the other hunter | — |

**Reward shaping (tuned values from `config.py` via `environment.py`):**
| Event | Hunter reward | Malware reward |
|---|---|---|
| Step with no progress | -0.01 | +0.01 |
| Successful `scan()` reveals infection | +1.0 | -0.5 |
| Correct `neutralize()` | +10.0 | -10.0 |
| False `neutralize()` attempt | -1.0 | — |
| Hunter corrupted | -2.0 | +2.0 |
| Episode timeout | -3.0 (both) | +5.0 |

---

### 4.2 `dqn_agent.py` — Generic DQN Brain

A from-scratch PyTorch DQN used as the base for all three agents (each gets **independent weights**):
- **Q-network**: MLP (2 hidden layers of 128), input = obs_dim, output = action_dim
- **Target network**: periodically-synced copy for stable targets
- **Replay buffer**: fixed-size circular buffer (50k capacity), list-based storage to avoid numpy object dtype issues
- **Epsilon-greedy**: linear decay from 1.0 → 0.05 over 2000 episodes
- **Loss**: Huber (SmoothL1) for robustness to sparse-reward outliers
- **Schema versioning**: checkpoints include version tag for backward compatibility

---

### 4.3 `agents.py` — Specialized Roles

- `HunterAgent(DQNAgent)`: action space = 13 (10 move + scan + neutralize + communicate)
- `MalwareAgent(DQNAgent)`: action space = 12 (10 move + attack + corrupt)
- Two `HunterAgent` instances with **completely independent weights** (R4.2)
- No references to `SandboxEnv` — agents receive only observation vectors

---

### 4.4 Persistence Across Simulations

Checkpoint files in `checkpoints/`:
- **Latest**: `hunter_1.pt`, `hunter_2.pt`, `malware.pt`
- **Snapshots**: `hunter_1_ep00100.pt`, `hunter_1_ep00500.pt`, etc.
- Each file contains: Q-network, target network, optimizer state, epsilon, train_step_count
- `try/finally` in `train.py` guarantees save on interruption (R5.1)

---

### 4.5 `observer.py` — Passive Logger

- `log_step()` / `log_episode_summary()` write JSON Lines to `logs/`
- **Proven passive**: test disables observer and confirms identical rewards (R3.1)
- Append-only, flush after each write (R3.2)
- Never returns values used by training logic

---

### 4.6 `visualize.py` — Visualization

- `render_live()`: matplotlib/networkx, cached spring layout (no node jumping), integrity-colored nodes, distinct agent markers
- `plot_learning_curves()`: reads `logs/episodes.jsonl`, produces 4 PNGs
- Read-only, never mutates state

---

### 4.7 `train.py` — Full Training Loop

```python
load_or_init_agents()
observer = Observer()
for episode in range(NUM_EPISODES):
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

---

### 4.8 `run_demo.py` — Deployment / Observation Mode

Separate entry point for watching trained agents:
- `--frozen` (default): `epsilon=0.0`, no `train_step()` → reproducible
- `--learning`: continues training while rendering
- `--checkpoint-episode N`: load specific snapshot (e.g., ep00500)
- `--episodes N`: run N episodes
- `--seed N`: fixed scenario
- `--no-render`: text output only

---

### 4.9 `isolation_check.py` — Enforcement Tool

AST-based scanner verifying `agents.py`, `dqn_agent.py`, `environment.py` import no forbidden modules (`os`, `sys`, `subprocess`, `socket`, `requests`, `urllib`, `shutil`, `ctypes`). Runs in CI/test pipeline.

---

## 5. How to Run

### Training
```bash
python train.py              # Full run (5000 episodes from config)
python train.py 1000         # Override episode count for testing
```

### Demo / Observation
```bash
python run_demo.py --frozen --episodes 5 --seed 42           # Watch latest checkpoint
python run_demo.py --frozen --checkpoint-episode 500 --episodes 1  # Watch specific stage
python run_demo.py --learning --episodes 10                    # Continue learning while watching
python run_demo.py --no-render --episodes 10                   # Fast text-only run
```

### Interactive Dashboard
```bash
cd project
python dashboard.py
```
Open `http://127.0.0.1:8050/`. The dashboard displays the live graph, current
episode/step/mode, and learning curves. Choose **Run frozen demo** to evaluate
the latest checkpoints without weight updates, or **Run learning demo** to
continue training from them. Set **Episodes per run** (1-10,000; defaults to
100) before starting; the run completes automatically at that limit.
**Stop after episode** still finishes the current episode before stopping.
Learning mode decays epsilon and saves the latest checkpoints after each
completed episode; episode logs continue after existing entries.

Use **Analyze last** to choose 1-10,000 recent episode-log records, then select
**Generate PDF report**. The report downloads in the browser and is also saved
under `project/logs/reports/`. It summarizes outcome counts and shares, episode
duration, per-agent reward and epsilon ranges, and rolling outcome/reward charts.
Reports are generated only after a dashboard demo has stopped or completed.
The append-only episode log does not include a mode or run ID, so a report can
combine records from earlier training and demo runs; its selected range is the
most recent log records, not a mode-filtered experiment.

The dashboard is a local development interface bound to `127.0.0.1:8050`, not
a production or remotely accessible service. State and controller-status
polling run once per second; metrics polling runs every three seconds. Each
poll avoids overlapping requests. Refresh the browser page after restarting
the server so it loads the current dashboard script.

### Checkpoint Comparison
```bash
python compare_checkpoints.py --checkpoint-episodes 100 500 2000 5000 --seed 42
```

### Tests
```bash
pytest test_environment.py test_dqn_trivial_task.py test_agents_wiring.py test_persistence.py test_observer_passivity.py test_visualize.py -v
pytest test_train_long_run.py -v
pytest test_run_demo.py -v
pytest test_dashboard.py -v
```

---

## 6. Results Summary

| Criteria (from PRD) | Status |
|---|---|
| Agents learn | ✅ Reward trends improve over episodes |
| Hunters improve search | ✅ Avg steps-to-detection decreases |
| Malware improves evasion | ⚠️ Survival time increases early, but malware win rate stays low (~7%) |
| Learning persists | ✅ Resume from checkpoint verified |
| Isolation holds | ✅ `isolation_check.py` passes |
| Observability works | ✅ Full episode reconstruction from `logs/` |

---

## 7. Known Issues & Future Work

- **Reward tuning needed**: Hunter rewards still negative despite 91% detection — step penalty vs. scan/neutralize bonus ratio likely off
- **Malware degenerate policy risk**: Survival reward may encourage "freeze" behavior
- **Longer training**: 5000+ episodes recommended for full convergence
- **Algorithm upgrade**: Swap DQN for PPO/MADDPG in future version
- **Dashboard deployment**: The interactive dashboard uses Flask's development server and is intended for local demos only

---

## 8. License & Attribution

This is a learning/research project. All code is original implementation.
