# DESIGN.md — Detailed Design Decisions
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent

This document captures the *why* behind design choices, and the specific
parameters you'll need to pin down as you implement. Update this file as
decisions change — it's meant to be a living record, not a one-time spec.

## 1. Sandbox Representation

**Decision: graph over grid.** A graph (nodes = files/processes/ports, edges
= connections) fits the "search a system for hidden malware" theme more
naturally than a 2D grid, and scales more flexibly (you can model dense
clusters, isolated subnets, etc. just by changing edge probabilities).

**Topology generation.** Use `networkx.gnp_random_graph(n, p)` for v1
simplicity (Erdős–Rényi random graph). Tune `p` (edge probability) so the
graph is connected but not fully connected — a sparse, somewhat clustered
graph makes the search problem meaningfully hard.

- Recommended starting point: `n=20`, `p=0.15`, with a connectivity check on
  `reset()` that regenerates if the graph isn't fully connected (malware
  trapped in an unreachable component would break the game).

## 2. Node State Schema

```python
@dataclass
class NodeState:
    integrity: float    # 1.0 (healthy) -> 0.0 (destroyed)
    visibility: float    # 0.0-1.0, baseline exposure to hunter sensing
    node_type: int       # 0=file, 1=process, 2=port
    is_infected: bool    # ground truth; hunters never observe this directly
```

**Why `visibility` is separate from `integrity`.** This lets you create
nodes that are "dark" (hard to sense) independent of whether they're
damaged — a more interesting search space than "damage = visible."

## 3. Observation Design (asymmetric by construction)

### Hunter observation
- Own position (one-hot or node index + coordinates if you embed nodes
  spatially for visualization).
- Integrity & visibility for nodes within sensing radius `r_hunter` (graph
  distance), zeroed/masked outside that radius — this is what creates
  "fog of war."
- Other hunter's position (always visible — they cooperate, so no fog
  between them).
- Own `corrupted_for` counter, normalized to [0,1].

**Deliberately excluded:** `is_infected` for any node, no matter the
distance. Hunters must infer infection from integrity drops, visibility
anomalies, or scan results — never read it.

### Malware observation
- Own position.
- Hunter positions **only if within `stealth_radius` of malware's current
  node** — outside that radius, malware gets no signal at all, forcing it
  to make hiding decisions partly under uncertainty.
- A self-computed "exposure risk" derived from how many hunters are nearby
  and how recently it was scanned — not a readout of hunters' belief state.

**Deliberately excluded:** hunters' corruption counters, hunters' learned
Q-values, or any insight into what the hunters currently believe.

### Rationale
Asymmetric, partial observability is what makes this an interesting RL
problem rather than a solved search. If you accidentally leak `is_infected`
into the hunter observation, hunters will trivially win every episode and
there is nothing to learn — double check this with a unit test, not just a
read-through.

## 4. Action Spaces

### Hunter actions
| Action | Effect |
|---|---|
| `move(neighbor_i)` | Move to an adjacent node |
| `scan()` | Reveal true `is_infected`/`integrity` at current node (costs a turn, doesn't move) |
| `neutralize()` | Attempt to neutralize malware at current node; succeeds only if malware is actually present there |
| `communicate()` | Share current belief (e.g. last scan results) with the other hunter |

### Malware actions
| Action | Effect |
|---|---|
| `move(neighbor_i)` | Move to an adjacent node |
| `attack(target)` | Reduce `integrity` of current or adjacent node |
| `corrupt(hunter_id)` | If a hunter is on the same/adjacent node, set their `corrupted_for` counter (disables scan/neutralize for N turns) |

## 5. Reward Shaping (starting values — expect to tune these)

| Event | Hunter reward | Malware reward | Rationale |
|---|---|---|---|
| Each step, no event | -0.01 | +0.01 | Time pressure on hunters; mild incentive for malware to simply survive |
| Successful `scan()` reveals infection | +1.0 | -0.5 | Reward genuine detection progress |
| Correct `neutralize()` | +10.0 | -10.0 | Clear win condition signal |
| Incorrect `neutralize()` attempt | -1.0 | — | Discourage spamming neutralize everywhere |
| Successful `corrupt()` | -2.0 (to corrupted hunter) | +2.0 | Penalize being caught off guard |
| Episode timeout (malware survives) | -3.0 (both hunters) | +5.0 | Penalize failure to find malware in time |

**Known risk:** if the survival reward (`+0.01`/step) outweighs the risk of
being found, malware may learn a degenerate "freeze in a far corner" policy.
If you observe this, either reduce the per-step survival reward, add a
mild cost for malware *not* acting (to discourage total passivity), or
increase hunter sensing radius slightly.

## 6. Termination Conditions

Episode ends when any of:
1. A hunter's `neutralize()` succeeds against the malware's current node →
   outcome `"neutralized"`.
2. Both hunters are simultaneously corrupted (`corrupted_for > 0` for both)
   → outcome `"corrupted"`.
3. `step_count >= max_steps` → outcome `"timeout"`.

## 7. DQN Hyperparameters (initial values, tune per PRD success criteria)

```python
LEARNING_RATE = 1e-3
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 2000
REPLAY_BUFFER_SIZE = 50_000
BATCH_SIZE = 64
TARGET_NETWORK_SYNC_EVERY = 500  # steps, not episodes
HIDDEN_LAYER_SIZES = [128, 128]
DEVICE = "cpu"                   # no GPU required for this network size
LIVE_RENDER_EVERY_N_EPISODES = 100  # periodic visual check during training
```

## 7a. Training vs. Deployment Mode (parameters specific to `run_demo.py`)

```python
DEMO_EPSILON = 0.0            # frozen mode: act purely on learned policy
DEMO_FROZEN_BY_DEFAULT = True # --learning flag overrides this to False
DEMO_RENDER_EVERY_STEP = True # unlike training, render every step, not sampled
```

**Why frozen is the default.** Epsilon=0 and no `train_step()` calls make a
demo run reproducible given a fixed seed — useful for showing/comparing
behavior. Learning-mode demos (`--learning`) are closer to the original
"learns from every simulation" framing, but sacrifice reproducibility since
behavior can shift mid-observation.

**Why keep multiple checkpoint snapshots, not just the latest.** Naming
checkpoints with an episode suffix (e.g. `hunter_1_ep0500.pt`,
`hunter_1_ep5000.pt`) lets you run `run_demo.py` against each stage on an
identical seed/scenario, which is the clearest way to *show* — not just
claim — that learning improved behavior over time.

## 7b. Interactive Dashboard

`dashboard.py` provides a local Flask UI over the existing simulation and
observer data; it does not introduce another environment or agent
implementation. The server binds to `127.0.0.1` on `DASHBOARD_PORT` (8050 by
default).

- **Frozen demo:** load the latest checkpoints, set epsilon to zero, and do
  not call `train_step()`.
- **Learning demo:** load the latest checkpoints, train during each episode,
  decay epsilon, and save each agent's latest checkpoint after every
  completed episode.
- **Stop control:** request a stop at the current episode boundary so a
  learning episode can finish its checkpoint save.
- **Live view:** publish graph state and agent positions to `/state`; read
  aggregate episode curves from `logs/episodes.jsonl` through `/metrics`.
  The page displays rewards, detection steps, corruption rate, and epsilon.

The browser polls state every `DASHBOARD_POLL_MS` (1000 ms), metrics every
three seconds, and control status every second. Each poll has an in-flight
guard so a slow request cannot accumulate overlapping requests. The interval
is passed explicitly into the rendered page; refresh the page after a server
restart to load updated scripts. This local development server is not intended
for remote or production access.

## 8. Network Input/Output Sizing

- Input dim = length of the observation vector (depends on `num_nodes` and
  sensing radius — compute this dynamically in `environment.py` rather than
  hardcoding, so changing `num_nodes` in `config.py` doesn't break the net).
- Output dim = size of that role's discrete action space (varies between
  hunter and malware — they are *not* the same size, so don't share a
  network class instance between roles even though the architecture is
  shared).

## 9. Randomization Strategy (why `reset()` randomizes topology)

Randomizing graph topology, node integrity/visibility, and starting
positions on every `reset()` (rather than training on one fixed graph)
forces agents to learn generalizable strategies (e.g. "search unexplored
high-visibility nodes first") instead of memorizing one specific map. This
is the single biggest factor in whether learned behavior looks intelligent
or just memorized.

## 10. Open Design Questions (track resolutions here as you decide them)

- [x] Exact sensing radius values for hunters and malware — **RESOLVED**: `r_hunter=2`, `stealth_radius=2` (graph distance), implemented in `environment.py` and verified via tests.
- [x] Whether `communicate()` should have a cost — **RESOLVED**: Currently free (no cost). Consider adding small cost if spamming becomes an issue in future iterations.
- [x] Whether to allow malware multiple simultaneous "infected" nodes — **DEFERRED**: v1 assumes single malware position = single infected node. Deferred to v2 with curriculum learning / league-style training.
