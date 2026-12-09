# RULES.md — Hard Constraints & Enforcement Rules
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent

These are non-negotiable rules for this project. Unlike DESIGN.md (which
captures tunable decisions), everything here should hold true for the whole
lifetime of the project, across any refactor.

## 1. Isolation Rules (Sandbox Must Be Air-Gapped)

**R1.1 — Agent and environment logic cannot access real systems.**
`agents.py`, `dqn_agent.py`, and `environment.py` must not import or call
OS, process, filesystem, or network APIs. `train.py` and `observer.py` may
write only project checkpoints and logs. `dashboard.py` is the sole HTTP
exception: it may serve the local UI and its own control/data routes on
`127.0.0.1` only; it must not proxy external services or expose agent logic
to remote clients.

**R1.2 — `agents.py` and `dqn_agent.py` are import-restricted.**
These two files may only import: `torch`, `numpy`, standard dataclasses/
typing utilities, and other modules from this same project. Enforce this
automatically with `isolation_check.py` (an `ast`-based static scanner) —
run it before every commit or training run, not just once.

**R1.3 — Agents never receive object references, only data.**
`select_action()` on any agent class takes a plain array/dict observation
— never a reference to `SandboxEnv` itself. If you ever find yourself
passing `env` into an agent's method, that's a rule violation; refactor so
`environment.py` computes whatever the agent needs and returns it as data.

**R1.4 — "Attack," "corrupt," "infect," "neutralize" are symbolic only.**
These mechanics must be implemented exclusively as mutations of
`SandboxEnv`'s own in-memory Python attributes (e.g. `node.integrity -= 0.3`).
They must never: write to real files, spawn processes, open sockets, or
affect anything outside the running Python object. This is both a safety
rule and a scope rule — it keeps the project honestly described as a
simulation.

**R1.5 — Optional but recommended: process-level isolation during training.**
When running long headless training sessions, prefer running `train.py`
with no network access and a filesystem that is read-only except for
`checkpoints/` and `logs/`. If using the dashboard, permit only its local
loopback interface. This is a defense-in-depth measure, not a substitute for
R1.1–R1.4.

## 2. Determinism & Reproducibility Rules

**R2.1 — Seed everything.**
`config.py` must expose a `SEED` value used to seed `numpy`, `torch`, and
Python's `random` at the start of `train.py`. Without this, you cannot
reliably reproduce a run to debug it.

**R2.2 — No hidden global mutable state.**
All mutable state (graph, agent positions, RNG) belongs inside
`SandboxEnv` or agent instances — never module-level global variables. This
is what makes it possible to run multiple independent sandboxes (e.g. for
parallel experiments) without them interfering with each other.

## 2a. Deployment/Observation Mode Rules

**R2a.1 — Frozen demo runs must be reproducible.**
`run_demo.py` in its default (`--frozen`) mode and dashboard frozen demos
must use epsilon 0 and never call `train_step()`. Given the same seed and
checkpoint, frozen behavior should be reproducible.

**R2a.2 — Learning-mode demos must be clearly labeled.**
When `run_demo.py` is run with `--learning` or a dashboard learning demo is
active, the mode/status must clearly indicate that weights are being updated,
so results are not mistaken for a frozen/reproducible evaluation.

**R2a.3 — Never call `.cuda()` unconditionally.**
All device placement goes through `config.DEVICE`, defaulting to `"cpu"`.
No file may hardcode a GPU-only code path — this project must run on a
GPU-less machine without modification.

**R2a.4 — Dashboard polling must remain bounded.**
The browser must not start another request for a poller while its previous
request is in flight. Render the configured state interval explicitly; the
default is one second. On transient control-poll failures, show a retry
status and allow the next scheduled poll to recover.

**R2a.5 — Dashboard controls preserve episode boundaries.**
The stop control requests termination after the active episode, allowing a
learning episode to finish its checkpoint save before reporting stopped.

## 3. Observer Rules

**R3.1 — The observer must be provably passive.**
`observer.py` functions must not return any value that `train.py` uses to
make decisions. Verify this periodically: comment out all `observer.*` calls
and confirm training metrics (reward curves) are statistically unchanged.

**R3.2 — Logs are append-only during a run.**
`observer.py` should never rewrite or delete prior log entries mid-run —
only append. This guarantees a crash mid-training doesn't corrupt earlier
episodes' records.

## 4. Fairness Rules (so the "game" stays meaningful)

**R4.1 — No agent observation may leak the other side's hidden state.**
Hunters' observations must never include `is_infected` for any node.
Malware's observation must never include hunters' internal `corrupted_for`
counters or anything else not derivable from what malware could plausibly
sense. Add a unit test asserting this explicitly — don't rely on
code review alone.

**R4.2 — Hunters share weights with no one but each other's architecture,
not parameters.**
`HunterAgent` x2 must have independent weight sets (two separate
`DQNAgent` instances). Do not accidentally instantiate one `DQNAgent` and
have both hunters call it — that collapses "two cooperating agents" into
"one agent controlling two bodies," which changes the nature of the project.

## 5. Persistence Rules

**R5.1 — Every simulation run must save before exiting.**
`train.py` must save all three agents' checkpoints on normal completion
*and* on interruption (wrap the training loop in a `try/finally` or signal
handler that saves on `KeyboardInterrupt`) — otherwise a long run that gets
stopped loses its progress, violating the "learn from previous mistakes"
goal.

**R5.2 — Loading must be backward compatible within a given schema
version.**
If you change `config.py`'s network architecture (hidden layer sizes,
observation dimension) in a way that makes old checkpoints incompatible,
bump a `SCHEMA_VERSION` constant and fail loudly (not silently) if a
checkpoint's version doesn't match — silent shape mismatches in PyTorch can
produce confusing runtime errors far from the actual cause.

## 6. Enforcement Checklist (run before considering any phase "done")

- [ ] `isolation_check.py` passes with zero forbidden imports found.
- [ ] Unit test confirms `HunterAgent` observation never contains
  `is_infected`.
- [ ] Unit test confirms `MalwareAgent` observation never contains hunter
  `corrupted_for` values.
- [ ] Disabling `observer.py` calls produces statistically identical reward
  curves over N episodes.
- [ ] Stopping and restarting `train.py` resumes learning without a
  visible dip/reset in reward curves.
- [ ] `SEED` in `config.py` produces identical results across two runs with
  no other changes.
- [ ] Dashboard binds only to loopback and the browser produces no
  overlapping state, metrics, or status requests during normal operation.
