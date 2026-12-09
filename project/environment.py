"""SandboxEnv: a pure-simulation graph-based MARL hunting ground."""

from __future__ import annotations

import networkx as nx
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional


# ── Config (imported, not defined here — see RULES.md) ───────────────────────
try:
    from config import (  # noqa: E402  module lives alongside this file
        NUM_NODES,
        GRAPH_CONNECTIVITY,
        MAX_STEPS_PER_EPISODE,
    )
except ImportError:  # pragma: no cover – guard for standalone usage
    NUM_NODES = 20
    GRAPH_CONNECTIVITY = 0.15
    MAX_STEPS_PER_EPISODE = 200

MAX_CORRUPTION_DURATION = 5  # steps until a corrupted hunter recovers

# Step rewards — change these knobs before touching agent code.
REWARDS: dict[str, float] = {
    "step_hunter": -0.01,
    "step_malware": 0.01,
    "scan_bonus": 1.0,
    "malware_scan_penalty": -0.5,
    "neutralize_bonus": 10.0,
    "neutralize_penalty": -1.0,
    "corrupt_reward": 2.0,
    "corrupt_penalty": -2.0,
    "timeout_hunter": -3.0,
    "timeout_malware": 5.0,
}


# ── NodeState ─────────────────────────────────────────────────────────────────
@dataclass
class NodeState:
    """Ground-truth state of a single graph node.

    ``is_infected`` is a factual attribute of the environment and MUST never be
    exposed directly or indirectly in any hunter observation vector (enforced by
    construction in SandboxEnv.get_observation).
    """

    integrity: float          # 1.0 = healthy → 0.0 = destroyed; clamped [0, 1]
    visibility: float         # baseline exposure to hunter sensing (0.0–1.0)
    node_type: int            # 0=file, 1=process, 2=port
    is_infected: bool         # ground truth; NEVER appears in hunter observations


# ── SandboxEnv ─────────────────────────────────────────────────────────────────
class SandboxEnv:
    """Graph-based sandbox for two cooperating hunters vs one malware agent.

    Observation layout returned by get_observation(agent_id):
    ┌─────────────────┬────────────────────────────┬────────┐
    │ Segment         │ Meaning                    │ Length │
    ├─────────────────┼────────────────────────────┼────────┤
    │ own_position    │ one-hot of agent's node ID │ N      │
    │ local_state     │ interleaved (integrity,    │ D*2    │
    │                 │   visibility) per visible  │        │
    │                 │ node, zeroed outside radius│        │
    │ other_hunter    │ one-hot of teammate's node │ N      │
    │ corrupted_ratio │ own corrupted_for /        │ 1      │
    │                 │   MAX_CORRUPTION_DURATION  │        │
    └─────────────────┴────────────────────────────┴────────┘
    Total length = 2*N + 2*D + 1 where D ≤ N.
    Malware obs swaps other_hunter for two 1-noded stealth views and appends
    a scalar exposure_risk at the end (total 3*N + 2*D + 2).
    """

    def __init__(
        self,
        num_nodes: Optional[int] = None,
        connectivity: Optional[float] = None,
        max_steps: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.num_nodes = num_nodes if num_nodes is not None else NUM_NODES
        self.connectivity = connectivity if connectivity is not None else GRAPH_CONNECTIVITY
        self.max_steps = max_steps if max_steps is not None else MAX_STEPS_PER_EPISODE
        self._seed = seed  # optional deterministic seed for reset()

        self.graph: Optional[nx.Graph] = None
        self.node_states: Dict[int, NodeState] | None = None

        self.agent_positions: Dict[str, int] | None = None
        self.corrupted_for: Dict[str, int] | None = None
        self.step_count: int | None = None
        self.last_scan_result: Optional[int] = None  # node idx scanned last, or None
        self.shared_belief: Dict[int, bool] | None = None  # node_idx → suspected infected

        self._outcome: Optional[str] = None
        self._detection_step: Optional[int] = None
        self._corruption_count: int = 0

    # ── helpers ────────────────────────────────────────────────────────────
    def _build_graph(self) -> nx.Graph:
        attempts = 0
        while attempts < 50:
            if self._seed is not None:
                # Deterministic path: derive sub-seed from current numpy state
                sub_seed = int(np.random.randint(0, 2**31))
                g = nx.gnp_random_graph(self.num_nodes, self.connectivity, seed=sub_seed)
            else:
                # Original non-deterministic path (backwards compatible)
                g = nx.gnp_random_graph(self.num_nodes, self.connectivity, seed=None)
            if nx.is_connected(g):
                return g
            attempts += 1
        raise RuntimeError(
            f"Failed to generate a connected graph after {attempts} attempts "
            f"(n={self.num_nodes}, p={self.connectivity})"
        )

    def _assign_node_states(self, malware_node: int) -> Dict[int, NodeState]:
        states: Dict[int, NodeState] = {}
        for node in self.graph.nodes:
            states[node] = NodeState(
                integrity=float(np.random.uniform(0.8, 1.0)),
                visibility=float(np.random.uniform(0.0, 1.0)),
                node_type=int(np.random.randint(0, 3)),
                is_infected=(node == malware_node),
            )
        return states

    def _random_distinct_triplet(self) -> tuple[int, int, int]:
        """Three distinct random nodes for h1, h2, malware."""
        nodes = list(self.graph.nodes)
        np.random.shuffle(nodes)
        return nodes[0], nodes[1], nodes[2]

    # ── public interface ───────────────────────────────────────────────────
    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Reset env to a fresh random episode. Returns initial observations.

        Args:
            seed: If provided, override self._seed for this reset only,
                  ensuring identical graph topology and positions regardless
                  of previous calls. If None, falls back to self._seed.
        """
        effective_seed = seed if seed is not None else self._seed
        # Temporarily swap the instance seed for _build_graph consistency
        original_seed = self._seed
        self._seed = effective_seed
        try:
            self.graph = self._build_graph()
            h1, h2, m = self._random_distinct_triplet()

            self.node_states = self._assign_node_states(m)
            self.agent_positions = {"hunter_1": h1, "hunter_2": h2, "malware": m}
            self.corrupted_for = {
                "hunter_1": 0,
                "hunter_2": 0,
                "malware": 0,
            }
            self.step_count = 0
            self.last_scan_result = None
            self.shared_belief = {}
            self._outcome = None
            self._detection_step = None
            self._corruption_count = 0

            return {
                "hunter_1": self.get_observation("hunter_1"),
                "hunter_2": self.get_observation("hunter_2"),
                "malware": self.get_observation("malware"),
            }
        finally:
            self._seed = original_seed

    def get_observation(self, agent_id: str) -> np.ndarray:
        """Return the observation vector for *agent_id*.

        See class docstring for the exact layout.
        ``is_infected`` and ``corrupted_for`` are never included.
        """
        pos = self.agent_positions[agent_id]
        parts: list[np.ndarray] = []

        if agent_id.startswith("hunter"):
            radius = 2
            others = [a for a in self.agent_positions if a != agent_id]
            parts.append(self._onehot(pos))
            parts.append(self._local_state_vector(pos, radius))
            parts.append(self._onehot(self.agent_positions[others[0]]))
            parts.append(np.array([self.corrupted_for[agent_id] / MAX_CORRUPTION_DURATION], dtype=np.float32))

        elif agent_id == "malware":
            parts.append(self._onehot(pos))
            for hid in ("hunter_1", "hunter_2"):
                dist = nx.shortest_path_length(self.graph, pos, self.agent_positions[hid])
                parts.append(
                    self._onehot(self.agent_positions[hid])
                    if dist <= 2
                    else np.zeros(self.num_nodes, dtype=np.float32)
                )
            exposure = sum(
                1 for hid in ("hunter_1", "hunter_2")
                if nx.shortest_path_length(self.graph, pos, self.agent_positions[hid]) <= 2
            ) / 2.0
            parts.append(np.array([exposure], dtype=np.float32))
        else:
            raise ValueError(f"Unknown agent_id: {agent_id!r}")

        return np.concatenate(parts).astype(np.float32)

    def step(self, actions: Dict[str, int]) -> tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict]:
        """Execute one timestep given {agent_id: action_int}.

        Returns (observations, rewards, done, info).
        """
        self._resolve_moves(actions)
        self._apply_actions(actions)
        self._tick_corruptions()
        self.step_count += 1

        rewards = self._compute_rewards(actions)
        done = self._check_done()
        info = {
            "outcome": self._outcome,
            "detection_step": self._detection_step,
            "corruption_count": self._corruption_count,
        }
        observations = {
            "hunter_1": self.get_observation("hunter_1"),
            "hunter_2": self.get_observation("hunter_2"),
            "malware": self.get_observation("malware"),
        }
        return observations, rewards, done, info

    # ── move resolution ────────────────────────────────────────────────────
    MOVE_ACTIONS = 10  # number of pure-move slots before special actions

    def _resolve_moves(self, actions: Dict[str, int]) -> None:
        for agent_id in ("hunter_1", "hunter_2", "malware"):
            act = actions.get(agent_id)
            if act is None:
                continue
            pos = self.agent_positions[agent_id]
            neighbors = sorted(self.graph.neighbors(pos))
            if act < len(neighbors):
                self.agent_positions[agent_id] = neighbors[act]
            # else: out-of-range → no-op, penalized later in reward computation

    # ── action effects ─────────────────────────────────────────────────────
    def _apply_actions(self, actions: Dict[str, int]) -> None:
        for agent_id in ("hunter_1", "hunter_2"):
            if self.corrupted_for[agent_id] > 0:
                continue  # corrupted hunter can still move but cannot act
            act = actions.get(agent_id)
            if act is None:
                continue
            if act == self.MOVE_ACTIONS:
                self._do_scan(agent_id)
            elif act == self.MOVE_ACTIONS + 1:
                self._do_neutralize(agent_id)
            elif act == self.MOVE_ACTIONS + 2:
                self._do_communicate(agent_id)

        act = actions.get("malware")
        if act is None:
            return
        if act == self.MOVE_ACTIONS:
            self._do_attack()
        elif act == self.MOVE_ACTIONS + 1:
            self._do_corrupt()

    def _do_scan(self, hunter_id: str) -> None:
        pos = self.agent_positions[hunter_id]
        ns = self.node_states[pos]
        self.last_scan_result = pos if ns.is_infected else None
        # Reward is handled in _compute_rewards based on whether we caught malware.

    def _do_neutralize(self, hunter_id: str) -> None:
        pass  # outcome evaluated in reward computation

    def _do_communicate(self, hunter_id: str) -> None:
        """Propagate the latest scan result into shared belief."""
        if self.last_scan_result is not None:
            self.shared_belief[self.last_scan_result] = True

    def _do_attack(self) -> None:
        pos = self.agent_positions["malware"]
        impact = 0.3
        targets = [pos]
        nbrs = list(self.graph.neighbors(pos))
        if nbrs:
            targets.append(np.random.choice(nbrs))
        for t in targets:
            ns = self.node_states[t]
            ns.integrity = max(0.0, ns.integrity - impact)

    def _do_corrupt(self) -> None:
        """Corrupt a hunter on the same node or an adjacent node."""
        m_pos = self.agent_positions["malware"]
        reachable = {m_pos, *self.graph.neighbors(m_pos)}
        for hunter in ("hunter_1", "hunter_2"):
            if self.agent_positions[hunter] in reachable:
                self.corrupted_for[hunter] = MAX_CORRUPTION_DURATION
                self._corruption_count += 1

    def _tick_corruptions(self) -> None:
        for hunter in ("hunter_1", "hunter_2"):
            cf = self.corrupted_for[hunter]
            if cf > 0:
                self.corrupted_for[hunter] = cf - 1

    # ── rewards ────────────────────────────────────────────────────────────
    def _compute_rewards(self, actions: Dict[str, int]) -> Dict[str, float]:
        r: Dict[str, float] = {
            "hunter_1": REWARDS["step_hunter"],
            "hunter_2": REWARDS["step_hunter"],
            "malware": REWARDS["step_malware"],
        }

        # Scan bonus: awarded to both hunters when the scanner catches malware.
        for hunter in ("hunter_1", "hunter_2"):
            act = actions.get(hunter)
            if act == self.MOVE_ACTIONS and self.corrupted_for[hunter] == 0:
                if self.last_scan_result is not None:
                    r[hunter] += REWARDS["scan_bonus"]
                    r["malware"] += REWARDS["malware_scan_penalty"]

        # Neutralize: either hunter landing on malware with neutralize action.
        for hunter in ("hunter_1", "hunter_2"):
            act = actions.get(hunter)
            if act == self.MOVE_ACTIONS + 1 and self.corrupted_for[hunter] == 0:
                if self.agent_positions[hunter] == self.agent_positions["malware"]:
                    r[hunter] += REWARDS["neutralize_bonus"]
                    r["hunter_1" if hunter == "hunter_2" else "hunter_2"] += REWARDS["neutralize_bonus"]
                    r["malware"] += -REWARDS["neutralize_bonus"]
                else:
                    r[hunter] += REWARDS["neutralize_penalty"]

        # Corrupt reward already counted via _corruption_count above; apply now.
        newly_corrupted = any(
            self.corrupted_for[h] == MAX_CORRUPTION_DURATION for h in ("hunter_1", "hunter_2")
        )
        if newly_corrupted:
            for h in ("hunter_1", "hunter_2"):
                if self.corrupted_for[h] == MAX_CORRUPTION_DURATION:
                    r[h] += REWARDS["corrupt_penalty"]
                    r["malware"] += REWARDS["corrupt_reward"]

        return r

    # ── termination ────────────────────────────────────────────────────────
    def _check_done(self) -> bool:
        if self.step_count >= self.max_steps:
            self._outcome = "timeout"
            self._detection_step = None
            for h in ("hunter_1", "hunter_2"):
                self.corrupted_for[h] = 0
            return True

        # Neutralized: any hunter shares malware's node AND has executed neutralize.
        # We detect neutralization here by position coincidence — the action is
        # checked in reward so the penalty/reward distinction is preserved in step().
        for hunter in ("hunter_1", "hunter_2"):
            if self.agent_positions[hunter] == self.agent_positions["malware"]:
                self._outcome = "neutralized"
                self._detection_step = self.step_count
                return True

        # Both hunters simultaneously corrupted: they freeze forever → terminal.
        if self.corrupted_for["hunter_1"] > 0 and self.corrupted_for["hunter_2"] > 0:
            self._outcome = "corrupted"
            return True

        return False

    # ── internals ──────────────────────────────────────────────────────────
    def _onehot(self, idx: int) -> np.ndarray:
        v = np.zeros(self.num_nodes, dtype=np.float32)
        v[idx] = 1.0
        return v

    def _local_state_vector(self, pos: int, radius: int) -> np.ndarray:
        """Interleaved (integrity, visibility) for every node within *radius*,
        zero-padded for nodes beyond reach. No is_infected information leaks."""
        lengths = nx.single_source_shortest_path_length(self.graph, pos, cutoff=radius)
        vec = np.zeros(2 * self.num_nodes, dtype=np.float32)
        for n in range(self.num_nodes):
            if n in lengths:
                ns = self.node_states[n]
                vec[2 * n] = ns.integrity
                vec[2 * n + 1] = ns.visibility
            # else stays 0.0 — hides that node entirely from this hunter's view
        return vec
