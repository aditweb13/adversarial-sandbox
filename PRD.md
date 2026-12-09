# PRD.md — Product Requirements Document
## Adversarial Sandbox: Deep RL White-Hat Agents vs. Malware Agent

## 1. Purpose

Build an original, self-contained simulation in which two cooperating
"white-hat" agents search for and neutralize a hidden "malware" agent inside
a custom sandbox environment, while the malware agent tries to stay hidden
and disrupt the hunters. All three agents learn via Deep Q-Networks (DQN),
with learning persisted across simulations. This is a research/learning
project, not a security product — no real exploits, malware, or system access
are involved anywhere.

## 2. Problem Statement

Most public RL environments are either single-agent or symmetric
multi-agent (same observation/action space for everyone). This project
needs an **asymmetric, competitive-cooperative** environment: two agents
with shared goals and partial information, versus one adversarial agent with
an opposing goal and different partial information. No existing off-the-shelf
environment fits this directly, so the sandbox must be built from scratch.

## 3. Goals

- G1: A deterministic, fully in-memory simulation environment (the "sandbox") with no external I/O.
- G2: Three independently-learning DQN agents: 2 hunters + 1 malware.
- G3: Persistent learning — agent weights carry over between simulation runs.
- G4: A passive external observer that logs every step without influencing outcomes.
- G5: Live and post-hoc visualization of agent behavior and learning trends,
  including a local interactive dashboard.
- G6: Clear isolation guarantees — agents cannot access anything outside the simulated graph.
- G7: Let a user start frozen or learning demos from the dashboard, observe
  live state and learning curves, and stop safely at an episode boundary.

## 4. Non-Goals

- NG1: This project does not implement or analyze real malware.
- NG2: This project is not a production security tool.
- NG3: Perfect "never repeats a mistake" guarantees are not a goal — gradual, measurable improvement is.
- NG4: Multiplayer/human-in-the-loop play is out of scope for v1.

## 5. Users / Audience

Primarily the project builder (you), for learning MARL (multi-agent RL) and
building a portfolio-worthy original project. Secondary audience: anyone you
show the project to (reviewers, classmates, potential employers) who should
be able to read the README and understand exactly what is and isn't real.

## 6. Success Criteria

| Criteria | Measure |
|---|---|
| Agents learn | Reward-per-episode trends improve over hundreds/thousands of episodes (not flat/random) |
| Hunters improve search | Average steps-to-detection decreases over training |
| Malware improves evasion | Average survival time increases early, then stabilizes against improving hunters |
| Learning persists | Re-running training after a stop/restart continues from prior performance, not from scratch |
| Isolation holds | Static check confirms no agent/env code imports OS/network/filesystem modules |
| Observability works | Every episode is fully reconstructable from logs alone |

## 7. Scope (v1)

- Graph-based sandbox, 15–60 nodes, randomized topology per episode.
- DQN (not more advanced algorithms like PPO/SAC) for v1 — simplest thing that demonstrates the full pipeline.
- Single-machine, CPU or single-GPU training — no distributed training in v1.
- Matplotlib/networkx for simulation visualization plus a local Flask
  dashboard for live graph, metrics, and demo controls; no custom game engine.

## 8. Future Scope (explicitly deferred)

- Swapping DQN for PPO or multi-agent-specific algorithms (MADDPG, QMIX).
- Larger/more realistic topologies (hundreds of nodes, hierarchical structure).
- Curriculum learning / league-style training (multiple malware "skill levels").

## 9. Constraints

- Agents must never import or call OS/network/filesystem APIs (hard isolation requirement, see RULES.md).
- All "attack," "corrupt," "infect," "neutralize" mechanics must be symbolic state mutations inside the sandbox's own data structures.
- Training must be resumable: stopping and restarting `train.py` must not lose prior learning.
- The dashboard must bind to loopback only, keep frozen demos inference-only,
  and save updated checkpoints after completed learning episodes.

## 10. Milestones (maps to TASK.md)

1. Sandbox environment functional with random-action agents.
2. Single DQN brain validated on a trivial single-agent task.
3. Three specialized agents wired into the sandbox.
4. Persistence (save/load) verified across multiple runs.
5. Observer logging verified as side-effect-free.
6. Visualization (live + aggregate) functional.
7. Full training loop stable over long runs (1000+ episodes).
8. Deployment/observation mode (`run_demo.py`) functional: loads checkpoints,
   runs frozen (or optionally still-learning) episodes, renders every step
   live, supports comparing behavior across multiple checkpoint stages.
9. Local dashboard functional: live graph and curves, frozen/learning
    controls, episode-boundary stop, and non-overlapping data polling.

## 11. Open Questions

- Exact reward magnitudes — will require iteration once agents are trainable (tracked in DESIGN.md).
- Whether to add a "difficulty curriculum" in v1 or defer to v2.
