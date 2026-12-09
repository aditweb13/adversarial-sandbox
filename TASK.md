# TASK.md — Build Task Breakdown
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent

Checklist-style breakdown, grouped by phase. Check items off as you complete
them. Each phase should be independently testable before moving to the next.

## Phase 0 — Setup

- [x] Create project folder structure (`environment.py`, `dqn_agent.py`,
  `agents.py`, `observer.py`, `visualize.py`, `train.py`, `config.py`,
  `isolation_check.py`, `checkpoints/`, `logs/`).
- [x] Set up virtual environment; install `torch`, `networkx`, `numpy`,
  `matplotlib`, `pandas`.
- [x] Write `config.py` with all hyperparameters from DESIGN.md Section 7.
- [x] Add `SEED` to `config.py` and seed `random`/`numpy`/`torch` in `train.py`.

## Phase 1 — Sandbox Environment

- [x] Define `NodeState` dataclass (DESIGN.md Section 2).
- [x] Implement `SandboxEnv.__init__` and `reset()`: generate random graph,
  randomize node states, randomize agent starting positions.
- [x] Add a connectivity check/regeneration loop in `reset()` so the graph is
  always fully connected.
- [x] Implement `get_observation(agent_id)` with asymmetric visibility rules
  (DESIGN.md Section 3) — hunters never see `is_infected`; malware never
  sees hunter internal status.
- [x] Implement `step(actions)`: resolve move/scan/neutralize for hunters,
  move/attack/corrupt for malware, per DESIGN.md Section 4.
- [x] Implement `_check_done()` with the three termination conditions
  (DESIGN.md Section 6).
- [x] **Test with random-action "agents"** (no learning yet) — run several
  episodes, print state transitions, confirm rules behave as intended
  before any RL code touches this file.
- [x] Write a unit test asserting hunter observations never contain
  `is_infected` (RULES.md R4.1).
- [x] Write a unit test asserting malware observations never contain
  hunter `corrupted_for` values (RULES.md R4.1).

## Phase 2 — Generic DQN Brain

- [x] Implement `QNetwork` (MLP) in `dqn_agent.py`.
- [x] Implement `ReplayBuffer` (fixed-size circular buffer).
- [x] Implement `DQNAgent` class: `select_action()` (epsilon-greedy),
  `store_transition()`, `train_step()`, `save()`, `load()`.
- [x] **Validate in isolation**: build a trivial single-agent test (one
  hunter searching for a *static*, non-learning target) and confirm reward
  trends upward over episodes before adding competition.
- [x] Run `isolation_check.py` against `dqn_agent.py` — confirm no forbidden
  imports.

## Phase 3 — Specialized Agents

- [x] Implement `HunterAgent(DQNAgent)` with hunter action-space mapping.
- [x] Implement `MalwareAgent(DQNAgent)` with malware action-space mapping.
- [x] Instantiate **two independent** `HunterAgent` objects (RULES.md R4.2
  — not one shared instance).
- [x] Wire all three agents into a basic loop against `SandboxEnv` (no
  persistence/observer/visualization yet) — confirm episodes run start to
  finish without errors.
- [x] Run `isolation_check.py` against `agents.py` — confirm no forbidden
  imports.

## Phase 4 — Persistence

- [x] Implement checkpoint save/load for all three agents (network,
  target network, optimizer state, epsilon value — RULES.md R5.2 schema
  versioning).
- [x] Add `try/finally` (or signal handler) in `train.py` to save on
  interruption, not just normal completion (RULES.md R5.1).
- [x] **Test**: run N episodes, stop, restart, confirm training resumes
  from saved state (reward curve has no reset/dip at the restart point).

## Phase 5 — Observer

- [x] Implement `observer.log_step()` and `observer.log_episode_summary()`,
  writing JSON Lines or CSV to `logs/`.
- [x] Confirm `observer.py` imports stay within the allowed set and never
  feeds data back into training decisions (RULES.md R3.1).
- [x] **Test**: disable all `observer.*` calls, run N episodes, compare
  reward curves to a run with the observer enabled — confirm no
  statistically meaningful difference.

## Phase 6 — Visualization

- [x] Implement `render_live()` — matplotlib/networkx rendering of current
  graph + agent positions, called every K steps during an episode.
- [x] Implement `plot_learning_curves()` — reads `logs/`, plots
  reward-per-episode (per agent), steps-to-detection trend, corruption-count
  trend.
- [x] **Test**: run a short training session, confirm both live rendering
  and post-run charts produce sensible, non-empty output.

## Phase 7 — Full Training Loop & Tuning

- [x] Assemble the full loop in `train.py` per ARCHITECTURE.md Section 2.6.
- [x] Run a long training session (1000+ episodes) and inspect learning
  curves against PRD.md Success Criteria.
- [x] Iterate on reward shaping (DESIGN.md Section 5) if malware converges
  to a degenerate "freeze" policy or hunters converge to random wandering.
- [x] Re-run the full RULES.md Section 6 enforcement checklist once the
  pipeline is stable.

## Phase 8 — Deployment & Observation Mode

This phase is distinct from Phase 7: training *learns*, this phase *watches*
already-learned behavior with learning switched off (or optionally still on).

- [x] Add `DEVICE = torch.device("cpu")` to `config.py` and pass it explicitly
  into `QNetwork`/`DQNAgent` construction — no GPU required for this project's
  network sizes; avoid any hardcoded `.cuda()` calls.
- [x] Create `run_demo.py`, separate from `train.py`:
  - [x] Loads the three agents' checkpoints from `checkpoints/`.
  - [x] Sets each agent's `epsilon = 0.0` (or near-zero) so behavior reflects
    the learned policy, not random exploration.
  - [x] Does **not** call `train_step()` — no learning happens during this
    run (default/"frozen" mode).
  - [x] Calls `visualize.render_live()` every step (not throttled) so the
    full episode is watchable in real time.
  - [x] Prints the final `info["outcome"]` at episode end.
- [x] Add a `--frozen` / `--learning` flag (or equivalent config toggle) to
  `run_demo.py`:
  - [x] `--frozen` (default): epsilon=0, no `train_step()` — clean,
    reproducible observation.
  - [x] `--learning`: agents keep calling `train_step()` and updating
    weights while being observed — matches the "learns from every
    simulation" framing, at the cost of reproducibility.
- [x] Add a periodic live-render hook inside `train.py` itself (e.g. every
  100 episodes, call `render_live()` for that one episode) so you can watch
  behavior evolve *during* training, not just at the end.
- [x] Keep multiple checkpoint snapshots at different training stages (e.g.
  episode 100, 500, 2000, 5000) rather than only the latest — name them
  distinctly, e.g. `checkpoints/hunter_1_ep0500.pt`.
- [x] Write a small comparison script (or extend `run_demo.py` with a
  `--checkpoint-episode` flag) that runs the same fixed random seed/scenario
  against several checkpoint stages, so you can directly compare early vs.
  late behavior on identical conditions.
- [x] **Test**: confirm a `--frozen` demo run produces identical behavior
  across repeated runs with the same seed (reproducibility check), and that
  a `--learning` run's behavior visibly drifts over repeated runs (learning
  check).
- [x] Add a local Flask dashboard (`dashboard.py`) with a live graph and
  reward, detection, corruption-rate, and epsilon learning curves.
- [x] Add dashboard controls for frozen inference, continued learning, and
  stopping after the current episode; save updated checkpoints after each
  completed learning episode.
- [x] Expose read-only state/metrics and demo-control endpoints, bound the
  server to loopback, and continue episode log numbering across dashboard
  runs.
- [x] Prevent overlapping browser polls, use a one-second state refresh, and
  show a retry status after control-poll failures.
- [x] Add dashboard endpoint/control tests and a rendered-HTML regression
  check for the configured poll interval.
- [x] Add a bounded episode-count control (1-10,000, default 100) to frozen
  and learning dashboard runs; complete automatically at the limit while
  preserving stop-after-current-episode behavior.
- [x] Add a report control for the latest 1-10,000 episode-log records; create
  a downloadable PDF saved under `project/logs/reports/` with outcome,
  duration, reward, epsilon, rolling-chart, and interpretation summaries.
- [x] Reject invalid run/report limits and prevent report generation while a
  dashboard-controlled demo is active.
- [x] Add focused tests for bounded runs, episode-boundary stopping, report
  downloads, and report/run-limit validation.

## Phase 9 — Documentation & Wrap-up

- [x] Keep README.md, TASK.md, ARCHITECTURE.md, DESIGN.md, PRD.md, MEMORY.md,
  and RULES.md aligned with the implemented system and local dashboard.
- [x] Resolve or explicitly defer the Open Design Questions in DESIGN.md
  Section 10.
- [x] Write a short "Results" section (can go in README.md) summarizing
  final learning curves and any interesting emergent behavior observed.
