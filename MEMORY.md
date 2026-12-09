# MEMORY.md — Project Context & Decision Log
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent

Purpose: a running log of *why* things are the way they are, so that
picking this project back up after a break (or handing it to a
collaborator, or asking an AI assistant for help later) doesn't require
re-deriving context from scratch. Update this after any significant
decision or pivot — treat it as the project's memory, separate from
DESIGN.md's tunable specs and RULES.md's hard constraints.

## 1. Project Origin & Intent

- This is an **original** project: a custom-built graph sandbox, not a
  wrapped third-party RL environment or game engine.
- Core idea: two cooperating "white-hat" agents hunt a hidden "malware"
  agent inside a simulated system; all three learn via Deep RL (DQN); the
  "malware" and its "attacks" are entirely symbolic/simulated — no real
  malware, exploits, or system access exist anywhere in this project.
- Explicit early decision: the three agents must be **cut off from the
  real external environment** — they can only ever see/affect the
  in-memory sandbox object. This was called out specifically by the
  project owner and is treated as a hard constraint, not a nice-to-have
  (see RULES.md Section 1).

## 2. Key Decisions Made So Far

| Decision | Chosen | Why | Date/Context |
|---|---|---|---|
| RL complexity | Deep RL (PyTorch DQN) over tabular Q-learning | Owner explicitly wants scalability and is comfortable with PyTorch | Early planning |
| Sandbox structure | Graph of nodes (files/processes/ports) over 2D grid | Fits the "search a system" theme better, more flexible topology | Early planning |
| Observation method | Both live visualization and post-run logs/charts | Owner wants to *watch* learning happen, not just read numbers after | Early planning |
| Interactive dashboard | Local Flask UI for live state, learning curves, and frozen/learning controls | Lets the owner watch and operate demos from the browser while reusing the existing simulation pipeline | Implemented after Phase 8 |
| Guidance style | Explain + design guidance; owner writes the actual code | Owner is comfortable with Python and PyTorch, wants to build it themselves | Stated directly by owner |
| Isolation | Hard air-gap between agents and real OS/filesystem/network | Owner raised this as an explicit requirement, twice | Stated directly by owner |
| Training location | Local (VS Code), not Colab | Networks are small MLPs — GPU gives negligible benefit; local gives faster iteration, reliable file persistence, and smoother live rendering | Discussed directly |
| Device | CPU-only (`torch.device("cpu")`) | Owner's local machine has no GPU; confirmed this is not a limitation for this project's network sizes | Discussed directly |
| Training vs. observation | `train.py` for batch training, `run_demo.py` for CLI observation, and `dashboard.py` for interactive frozen/learning demos | The dashboard reuses the same episode pipeline; there is no separate environment or agent implementation | Dashboard added after Phase 8 |

## 3. Documents Produced & Their Roles

- **README.md** — entry point: overview, vocabulary, architecture summary,
  build order, honest caveats, success criteria.
- **PRD.md** — product requirements: goals, non-goals, success criteria,
  scope boundaries, milestones.
- **ARCHITECTURE.md** — technical structure: file responsibilities, data
  contracts, isolation architecture, persistence architecture.
- **dashboard.py** — local browser interface; documented in
  ARCHITECTURE.md and DESIGN.md.
- **DESIGN.md** — detailed, tunable design decisions: topology generation,
  observation vectors, action spaces, reward values, hyperparameters. This
  is the file most likely to change as implementation proceeds — treat its
  "Open Design Questions" section as a live backlog.
- **RULES.md** — hard constraints that should **not** change across
  refactors: isolation rules, determinism rules, observer passivity rules,
  fairness rules, persistence rules, plus an enforcement checklist.
- **TASK.md** — the actual step-by-step build checklist, phase by phase,
  cross-referencing DESIGN.md and RULES.md items.
- **MEMORY.md** (this file) — context and rationale, for continuity.

## 4. Things Explicitly Ruled Out / Deferred

- No real malware code, exploits, or security-tool functionality at any
  point — this is a simulation end to end (PRD.md Non-Goals).
- No advanced MARL algorithms (PPO, MADDPG, QMIX) in v1 — DQN first, to get
  the full pipeline working before adding algorithmic complexity (PRD.md
  Future Scope).
- The dashboard is local-only and complements matplotlib/networkx; it is
  not a production or remotely accessible service.
- No multiplayer/human-in-the-loop interaction in v1.

## 5. Known Risks Flagged Early (watch for these during implementation)

- **Non-stationarity**: training three simultaneously-learning agents can
  be unstable; if learning curves oscillate badly, consider freezing one
  side's weights periodically (see ARCHITECTURE.md/DESIGN.md discussion).
- **Reward hacking / degenerate policies**: malware may learn to "freeze in
  a corner" if survival reward outweighs detection risk; watch for this in
  Phase 7 tuning (DESIGN.md Section 5).
- **Observation leakage**: easy to accidentally leak hidden state (e.g.
  `is_infected`) into an agent's observation vector by mistake, which would
  make the environment trivial/uninteresting — mitigated by explicit unit
  tests (RULES.md R4.1).

## 6. How to Resume This Project After a Break

1. Re-read README.md for the big picture.
2. Check TASK.md for the last unchecked item — that's where to continue.
3. Check DESIGN.md Section 10 (Open Design Questions) for anything left
   undecided.
4. Check this file's Section 2 (Key Decisions) to recall *why* things are
   built the way they are before changing them.
5. Re-run the RULES.md Section 6 enforcement checklist after resuming work,
   especially if time has passed and dependencies may have changed.

## 7. Changelog (append new entries here as the project evolves)

- Initial planning and full documentation set created (README, PRD,
  ARCHITECTURE, DESIGN, RULES, TASK, MEMORY) before any code was written.
  Owner chose to implement the code themselves with design-level guidance
  only.
- Added a formal **Deployment & Observation Mode** (Phase 8 in TASK.md,
  Sections 2.8–2.9 in ARCHITECTURE.md, Section 7a in DESIGN.md): a separate
  `run_demo.py` script, frozen vs. learning observation modes, CPU-only
  device config, periodic live-render during training, and multi-checkpoint
  comparison. Clarified that training happens *inside* the sandbox from
  episode 1 — there is no separate "build agents, then insert into
  environment" step; "dropping agents in to observe" refers to loading
  trained checkpoints into the separate inference-only script.
- Added the local interactive dashboard: frozen inference and learning
  demos, live graph/curve updates, episode-boundary stopping, and per-episode
  learning checkpoint saves. The dashboard binds to loopback; browser polling
  is single-flight with a one-second state interval. A missing Jinja poll
  interval caused request flooding; the interval is now passed explicitly
  and the browser must reload after server restarts.
