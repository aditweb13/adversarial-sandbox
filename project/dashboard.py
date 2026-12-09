"""Web-based dashboard for MARL sandbox — replaces matplotlib live window.

Runs a Flask server in a background thread, serving:
- GET /state   : current graph state + agent positions (JSON)
- GET /metrics : learning curves from logs/episodes.jsonl (JSON)
- GET /        : HTML page with live graph + charts (Chart.js via CDN)

Optional, off by default. Enable with --dashboard flag in train.py/run_demo.py.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from flask import Flask, Response, jsonify, render_template_string, request, send_file

import config
from episode_report import generate_episode_report


# ── Thread-safe shared state ────────────────────────────────────────────────────
class DashboardState:
    """Single-writer (train.py/run_demo.py), multi-reader (dashboard endpoints)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "episode": 0,
            "step": 0,
            "mode": "idle",  # "training" | "frozen" | "learning"
            "nodes": [],
            "edges": [],
            "agent_positions": {"hunter_1": 0, "hunter_2": 0, "malware": 0},
            "ground_truth_infected_node": None,
            "timestamp": 0.0,
            "outcomes": {"neutralized": 0, "corrupted": 0, "timeout": 0},
            "eps_history": {"hunter_1": [], "hunter_2": [], "malware": []},
        }

    def update(
        self,
        episode: int,
        step: int,
        mode: str,
        graph,
        agent_positions: dict[str, int],
        ground_truth_infected_node: Optional[int],
        node_states: dict,
        outcomes: dict[str, int] = None,
        eps_history: dict[str, list] = None,
    ) -> None:
        """Called by train.py/run_demo.py after each step — must be fast."""
        with self._lock:
            # Build node list
            nodes = []
            for n in sorted(graph.nodes()):
                ns = node_states[n]
                nodes.append({
                    "id": n,
                    "integrity": ns.integrity,
                    "visibility": ns.visibility,
                    "node_type": ns.node_type,
                    "is_infected": ns.is_infected,
                })

            edges = [{"source": u, "target": v} for u, v in graph.edges()]

            self._data = {
                "episode": episode,
                "step": step,
                "mode": mode,
                "nodes": nodes,
                "edges": edges,
                "agent_positions": dict(agent_positions),
                "ground_truth_infected_node": ground_truth_infected_node,
                "timestamp": time.time(),
                "outcomes": outcomes or {"neutralized": 0, "corrupted": 0, "timeout": 0},
                "eps_history": eps_history or {"hunter_1": [], "hunter_2": [], "malware": []},
            }

    def snapshot(self) -> dict[str, Any]:
        """Called by /state endpoint — read-only, returns a copy."""
        with self._lock:
            return dict(self._data)


# Global instance (imported by train.py/run_demo.py to update, by dashboard to read)
dashboard_state = DashboardState()

_control_lock = threading.Lock()
_control_state: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "mode": "idle",
    "episode": 0,
    "requested_episodes": 0,
    "error": None,
}
_demo_stop_event: Optional[threading.Event] = None


def _run_controlled_demo(
    mode: str,
    stop_event: threading.Event,
    max_episodes: int = config.DASHBOARD_DEFAULT_EPISODES,
) -> None:
    """Run a bounded number of dashboard-controlled episodes."""
    global _demo_stop_event
    try:
        from checkpoint_utils import checkpoint_path
        from observer import Observer
        from run_demo import load_agents
        from train import run_one_episode

        config.seed_everything()
        hunter_1, hunter_2, malware = load_agents(None)
        agents = {
            "hunter_1": hunter_1,
            "hunter_2": hunter_2,
            "malware": malware,
        }
        if mode == "frozen":
            for agent in agents.values():
                agent.epsilon = 0.0

        observer = Observer()
        completed_episodes = 0
        logged_episodes = _read_episodes_log()["episodes"]
        log_episode = max(logged_episodes, default=-1) + 1
        epsilon_range = config.EPSILON_START - config.EPSILON_END
        current_epsilon = min(agent.epsilon for agent in agents.values())
        learning_episode = 0
        if epsilon_range > 0:
            learning_episode = round(
                (config.EPSILON_START - current_epsilon)
                / epsilon_range
                * config.EPSILON_DECAY_EPISODES
            )
        with _control_lock:
            _control_state["status"] = "running"
        while not stop_event.is_set() and completed_episodes < max_episodes:
            run_one_episode(
                episode=log_episode + completed_episodes,
                hunter_1=hunter_1,
                hunter_2=hunter_2,
                malware=malware,
                observer=observer,
                render=False,
                train=mode == "learning",
                dashboard_mode=mode,
            )

            if mode == "learning":
                for agent in agents.values():
                    agent.decay_epsilon(learning_episode + completed_episodes)
                    agent.save(str(checkpoint_path(agent.name)))

            completed_episodes += 1
            with _control_lock:
                _control_state["episode"] = completed_episodes

        with _control_lock:
            _control_state["status"] = (
                "completed" if completed_episodes >= max_episodes else "stopped"
            )
    except Exception as exc:
        with _control_lock:
            _control_state["status"] = "error"
            _control_state["error"] = str(exc)
    finally:
        with _control_lock:
            _control_state["running"] = False
            _demo_stop_event = None


# ── Flask app ───────────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/state")
def state_endpoint() -> Response:
    """Current graph + agent positions (read-only)."""
    return jsonify(dashboard_state.snapshot())


@app.route("/metrics")
def metrics_endpoint() -> Response:
    """Learning curves from logs/episodes.jsonl."""
    data = _read_episodes_log()
    return jsonify(data)


@app.route("/control/status")
def control_status_endpoint() -> Response:
    with _control_lock:
        return jsonify(dict(_control_state))


@app.route("/control/start", methods=["POST"])
def control_start_endpoint() -> tuple[Response, int] | Response:
    global _demo_stop_event
    payload = request.get_json(silent=True)
    mode = payload.get("mode") if isinstance(payload, dict) else None
    if mode not in ("frozen", "learning"):
        return jsonify({"error": "Choose either frozen or learning mode."}), 400
    episodes = payload.get("episodes", config.DASHBOARD_DEFAULT_EPISODES)
    if (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes < 1
        or episodes > config.DASHBOARD_MAX_EPISODES
    ):
        return jsonify({
            "error": "Episode limit must be an integer from 1 to %d."
            % config.DASHBOARD_MAX_EPISODES
        }), 400

    with _control_lock:
        if _control_state["running"]:
            return jsonify({"error": "A demo is already running."}), 409

        stop_event = threading.Event()
        _demo_stop_event = stop_event
        _control_state.update({
            "running": True,
            "status": "starting",
            "mode": mode,
            "episode": 0,
            "requested_episodes": episodes,
            "error": None,
        })
        worker = threading.Thread(
            target=_run_controlled_demo,
            args=(mode, stop_event, episodes),
            daemon=True,
        )
        try:
            worker.start()
        except RuntimeError as exc:
            _demo_stop_event = None
            _control_state.update({
                "running": False,
                "status": "error",
                "error": str(exc),
            })
            return jsonify({"error": str(exc)}), 500

    return jsonify({"status": "starting", "mode": mode, "episodes": episodes}), 202


@app.route("/control/stop", methods=["POST"])
def control_stop_endpoint() -> tuple[Response, int] | Response:
    with _control_lock:
        if not _control_state["running"] or _demo_stop_event is None:
            return jsonify({"error": "No demo is running."}), 409
        _control_state["status"] = "stopping"
        _demo_stop_event.set()
        return jsonify({"status": "stopping"}), 202


@app.route("/reports/generate", methods=["POST"])
def generate_report_endpoint() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True)
    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes < 1
        or episodes > config.DASHBOARD_MAX_EPISODES
    ):
        return jsonify({
            "error": "Choose 1 to %d episode records to analyze."
            % config.DASHBOARD_MAX_EPISODES
        }), 400

    with _control_lock:
        if _control_state["running"]:
            return jsonify({
                "error": "Wait for the current demo to finish before generating a report."
            }), 409

    log_path = Path("logs/episodes.jsonl")
    if not log_path.is_file():
        return jsonify({"error": "No episode log is available yet."}), 404

    try:
        report_path = generate_episode_report(
            log_path=log_path,
            output_dir=Path("logs/reports"),
            episode_limit=episodes,
        )
    except ValueError as exc:
        app.logger.error("Episode report input is invalid: %s", exc)
        return jsonify({"error": str(exc)}), 422
    except OSError:
        app.logger.exception("Unable to write the episode report.")
        return jsonify({
            "error": "Unable to write the report. Check the logs folder and try again."
        }), 500

    return send_file(
        report_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=report_path.name,
    )


@app.route("/")
def index() -> str:
    """Dashboard HTML page."""
    return render_template_string(
        DASHBOARD_HTML,
        port=config.DASHBOARD_PORT,
        poll_ms=config.DASHBOARD_POLL_MS,
        default_episodes=config.DASHBOARD_DEFAULT_EPISODES,
        max_episodes=config.DASHBOARD_MAX_EPISODES,
    )


def _read_episodes_log() -> dict[str, list]:
    """Parse logs/episodes.jsonl into arrays for charting."""
    path = Path("logs/episodes.jsonl")
    if not path.exists():
        return {
            "episodes": [],
            "rewards_hunter_1": [],
            "rewards_hunter_2": [],
            "rewards_malware": [],
            "steps_to_detection": [],
            "detection_episodes": [],
            "corruption_rate": [],
            "eps_hunter_1": [],
            "eps_hunter_2": [],
            "eps_malware": [],
        }

    episodes = []
    rewards_h1 = []
    rewards_h2 = []
    rewards_m = []
    steps_det = []
    det_eps = []
    corr_rate = []
    eps_h1 = []
    eps_h2 = []
    eps_m = []

    window = 50
    corr_window = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            episodes.append(ep.get("episode", len(episodes)))

            total_r = ep.get("total_rewards", {})
            rewards_h1.append(total_r.get("hunter_1", 0))
            rewards_h2.append(total_r.get("hunter_2", 0))
            rewards_m.append(total_r.get("malware", 0))

            # Detection time
            outcome = ep.get("outcome")
            duration = ep.get("duration_steps", 0)
            if outcome == "neutralized":
                steps_det.append(duration)
                det_eps.append(ep.get("episode", len(episodes)))
            else:
                steps_det.append(None)

            # Corruption rolling rate
            corr_window.append(1 if outcome == "corrupted" else 0)
            if len(corr_window) > window:
                corr_window.pop(0)
            corr_rate.append(sum(corr_window) / len(corr_window))

            # Epsilons
            eps = ep.get("epsilon_values", {})
            eps_h1.append(eps.get("hunter_1", 0))
            eps_h2.append(eps.get("hunter_2", 0))
            eps_m.append(eps.get("malware", 0))

    return {
        "episodes": episodes,
        "rewards_hunter_1": rewards_h1,
        "rewards_hunter_2": rewards_h2,
        "rewards_malware": rewards_m,
        "steps_to_detection": steps_det,
        "detection_episodes": det_eps,
        "corruption_rate": corr_rate,
        "eps_hunter_1": eps_h1,
        "eps_hunter_2": eps_h2,
        "eps_malware": eps_m,
    }


def run_server() -> None:
    """Start Flask server (called in background thread)."""
    app.run(host="127.0.0.1", port=config.DASHBOARD_PORT, debug=False, use_reloader=False)


# ── HTML template ───────────────────────────────────────────────────────────────
DASHBOARD_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>MARL Sandbox Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; margin: 0; background: #1a1a2e; color: #eaeaea; min-height: 100vh; }
    .header { display: flex; justify-content: space-between; align-items: center; padding: 12px 24px; background: #16213e; border-bottom: 1px solid #0f3460; flex-shrink: 0; }
    .header h1 { margin: 0; font-size: 1.2rem; }
    .status { display: flex; gap: 16px; font-size: 0.9rem; flex-wrap: wrap; }
    .status .badge { padding: 2px 8px; border-radius: 4px; font-weight: 600; white-space: nowrap; }
    .badge.training { background: #e94560; }
    .badge.frozen { background: #0f3460; color: #a0c4ff; }
    .badge.learning { background: #e94560; }
    .run-controls, .report-controls { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 24px; background: #121b33; border-bottom: 1px solid #0f3460; flex-wrap: wrap; }
    .run-settings, .run-actions, .report-form, .report-feedback { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .control-field { display: inline-flex; align-items: center; gap: 8px; color: #c1cde0; font-size: 0.9rem; }
    input[type="number"] { width: 92px; border: 1px solid #426087; border-radius: 5px; padding: 7px 8px; background: #0d1b2a; color: #eaeaea; font: inherit; }
    input[type="number"]:focus-visible { outline: 2px solid #a0c4ff; outline-offset: 2px; }
    input[type="number"]:disabled { opacity: 0.5; cursor: not-allowed; }
    button { border: 1px solid #426087; border-radius: 5px; padding: 8px 12px; background: #1b2948; color: #eaeaea; font: inherit; cursor: pointer; }
    button:hover:not(:disabled) { background: #263a60; }
    button:focus-visible { outline: 2px solid #a0c4ff; outline-offset: 2px; }
    button.primary { background: #176b70; border-color: #45b7d1; }
    button.primary:hover:not(:disabled) { background: #1d8185; }
    button.stop { border-color: #8d4651; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #runStatus { color: #c1cde0; font-size: 0.9rem; }
    #reportStatus { color: #c1cde0; font-size: 0.85rem; }
    #reportDownload { color: #a0c4ff; text-underline-offset: 3px; }
    #reportDownload[hidden] { display: none; }
    .container { display: grid; grid-template-columns: 1fr 480px; gap: 16px; padding: 16px; min-height: calc(100vh - 120px); }
    @media (max-width: 1100px) { .container { grid-template-columns: 1fr; } }
    .panel { background: #16213e; border-radius: 8px; padding: 16px; border: 1px solid #0f3460; display: flex; flex-direction: column; min-height: 0; }
    .panel h2 { margin: 0 0 12px; font-size: 1rem; color: #a0c4ff; flex-shrink: 0; }
    #graph { width: 100%; height: 100%; background: #0d1b2a; border-radius: 4px; flex: 1; min-height: 350px; }
    .chart-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
    @media (max-width: 700px) { .chart-row { grid-template-columns: 1fr; } }
    canvas { background: #0d1b2a; border-radius: 4px; width: 100%; height: 220px; }
    .legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; font-size: 0.8rem; }
    .legend-item { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
    .legend-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
    .analysis-panel { margin-top: 16px; padding: 12px; background: #0f3460; border-radius: 4px; font-size: 0.85rem; line-height: 1.4; border-left: 3px solid #a0c4ff; }
    .analysis-panel h3 { margin: 0 0 8px; font-size: 0.9rem; color: #a0c4ff; }
    .metric-info { margin-bottom: 8px; }
    .metric-title { font-weight: 600; color: #45b7d1; }
    details summary { cursor: pointer; color: #aaa; font-size: 0.8rem; margin-top: 12px; outline: none; }
    details[open] summary { margin-bottom: 8px; }
  </style>
</head>
<body>
  <div class="header">
    <h1>MARL Sandbox Dashboard</h1>
    <div class="status">
      <span>Episode: <strong id="ep">0</strong></span>
      <span>Step: <strong id="step">0</strong></span>
      <span>Mode: <strong id="mode" class="badge idle">idle</strong></span>
      <span>Infected: <strong id="infected">?</strong></span>
    </div>
  </div>
  <div class="run-controls">
    <div class="run-settings">
      <label class="control-field" for="episodeLimit">
        Episodes per run
        <input id="episodeLimit" type="number" min="1" max="{{ max_episodes }}" value="{{ default_episodes }}" step="1" required>
      </label>
      <div class="run-actions">
        <button type="button" data-mode="frozen">Run frozen demo</button>
        <button type="button" data-mode="learning" class="primary">Run learning demo</button>
        <button type="button" id="stopDemo" class="stop" disabled>Stop after episode</button>
      </div>
    </div>
    <span id="runStatus" role="status" aria-live="polite">No dashboard demo running</span>
  </div>
  <div class="report-controls">
    <div class="report-form">
      <label class="control-field" for="reportLimit">
        Analyze last
        <input id="reportLimit" type="number" min="1" max="{{ max_episodes }}" value="{{ default_episodes }}" step="1" required>
        episode records
      </label>
      <button type="button" id="generateReport">Generate PDF report</button>
    </div>
    <div class="report-feedback">
      <span id="reportStatus" role="status" aria-live="polite">Reports are saved under logs/reports.</span>
      <a id="reportDownload" hidden>Download report</a>
    </div>
  </div>
  <div class="container">
    <div class="panel" style="display: flex; flex-direction: column; min-height: 0; height: calc(100vh - 130px);">
      <h2>Live Graph</h2>
      <svg id="graph" viewBox="-1.3 -1.3 2.6 2.6" preserveAspectRatio="xMidYMid meet" style="flex: 1; min-height: 350px;"></svg>
      <div class="legend">
        <div class="legend-item"><div class="legend-dot" style="background:#4ecdc4"></div>Hunter 1</div>
        <div class="legend-item"><div class="legend-dot" style="background:#45b7d1"></div>Hunter 2</div>
        <div class="legend-item"><div class="legend-dot" style="background:#ff6b6b"></div>Malware</div>
        <div class="legend-item"><div class="legend-dot" style="background:#2ecc71"></div>Healthy Node</div>
        <div class="legend-item"><div class="legend-dot" style="background:#e74c3c"></div>Damaged Node</div>
        <div class="legend-item"><div class="legend-dot" style="background:#f39c12; border:2px solid #f39c12"></div>Infected (ground truth)</div>
      </div>
    </div>
    <div class="panel charts-container" style="display: flex; flex-direction: column; min-height: 0; height: calc(100vh - 130px);">
      <h2>Learning Curves</h2>
      <div class="charts-container" style="flex: 1; overflow-y: auto; min-height: 0;">
        <div class="chart-row">
          <div><canvas id="chartRewards"></canvas></div>
          <div><canvas id="chartDetection"></canvas></div>
        </div>
        <div class="chart-row">
          <div><canvas id="chartCorruption"></canvas></div>
          <div><canvas id="chartEpsilon"></canvas></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const stateUrl = "/state";
    const metricsUrl = "/metrics";
    let layout = null; // cached node positions {id: [x,y]}
    let charts = {};
    let lastOutcomes = {};
    let statePollInFlight = false;
    let metricsPollInFlight = false;
    let controlPollInFlight = false;

    // ── Poll /state every second ────────────────────────────────────────────
    async function pollState() {
      if (statePollInFlight) return;
      statePollInFlight = true;
      try {
        const res = await fetch(stateUrl);
        if (!res.ok) throw new Error("Unable to read dashboard state");
        const data = await res.json();
        updateUI(data);
        drawGraph(data);
      } catch (e) {
        console.warn("state poll failed", e);
      } finally {
        statePollInFlight = false;
      }
    }

    // ── Poll /metrics every 3s ──────────────────────────────────────────────
    async function pollMetrics() {
      if (metricsPollInFlight) return;
      metricsPollInFlight = true;
      try {
        const res = await fetch(metricsUrl);
        if (!res.ok) throw new Error("Unable to read dashboard metrics");
        const data = await res.json();
        updateCharts(data);
      } catch (e) {
        console.warn("metrics poll failed", e);
      } finally {
        metricsPollInFlight = false;
      }
    }

    async function pollControlStatus() {
      if (controlPollInFlight) return;
      controlPollInFlight = true;
      try {
        const res = await fetch("/control/status");
        if (!res.ok) throw new Error("Unable to read demo status");
        updateControlStatus(await res.json());
      } catch (e) {
        document.getElementById("runStatus").textContent = "Dashboard connection interrupted; retrying.";
      } finally {
        controlPollInFlight = false;
      }
    }

    function updateControlStatus(data) {
      const active = data.running;
      document.querySelectorAll(".run-actions [data-mode]").forEach(button => {
        button.disabled = active;
      });
      document.getElementById("episodeLimit").disabled = active;
      document.getElementById("stopDemo").disabled = !active;
      document.getElementById("reportLimit").disabled = active;
      document.getElementById("generateReport").disabled = active;
      const status = document.getElementById("runStatus");
      if (data.status === "error") {
        status.textContent = "Demo failed: " + data.error;
      } else if (active) {
        status.textContent = (data.status === "stopping" ? "Stopping after this episode · " : "Running · ")
          + data.mode + " · " + data.episode + " of " + data.requested_episodes + " episodes";
      } else if (data.status === "completed") {
        status.textContent = "Completed · " + data.mode + " · " + data.episode + " episodes";
      } else if (data.status === "stopped") {
        status.textContent = "Stopped · " + data.mode + " · " + data.episode + " episodes completed";
      } else {
        status.textContent = "No dashboard demo running";
      }
    }

    async function postControl(path, payload) {
      const status = document.getElementById("runStatus");
      try {
        const res = await fetch(path, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload || {})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Dashboard control request failed");
        await pollControlStatus();
      } catch (e) {
        status.textContent = e.message;
      }
    }

    document.querySelectorAll(".run-actions [data-mode]").forEach(button => {
      button.addEventListener("click", () => {
        const episodes = Number(document.getElementById("episodeLimit").value);
        const status = document.getElementById("runStatus");
        if (!Number.isInteger(episodes) || episodes < 1 || episodes > {{ max_episodes }}) {
          status.textContent = "Choose between 1 and {{ max_episodes }} episodes.";
          return;
        }
        postControl("/control/start", { mode: button.dataset.mode, episodes });
      });
    });
    document.getElementById("stopDemo").addEventListener("click", () => postControl("/control/stop"));

    let reportObjectUrl = null;
    async function generateReport() {
      const button = document.getElementById("generateReport");
      const input = document.getElementById("reportLimit");
      const status = document.getElementById("reportStatus");
      const link = document.getElementById("reportDownload");
      const episodes = Number(input.value);
      if (!Number.isInteger(episodes) || episodes < 1 || episodes > {{ max_episodes }}) {
        status.textContent = "Choose between 1 and {{ max_episodes }} episode records.";
        return;
      }

      button.disabled = true;
      status.textContent = "Generating report...";
      try {
        const response = await fetch("/reports/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ episodes })
        });
        if (!response.ok) {
          const error = await response.json();
          throw new Error(error.error || "Report generation failed.");
        }
        if (!(response.headers.get("content-type") || "").includes("application/pdf")) {
          throw new Error("The server did not return a PDF report.");
        }
        const blob = await response.blob();
        if (reportObjectUrl) URL.revokeObjectURL(reportObjectUrl);
        reportObjectUrl = URL.createObjectURL(blob);
        const disposition = response.headers.get("content-disposition") || "";
        const filename = disposition.match(/filename="?([^";]+)"?/i);
        link.href = reportObjectUrl;
        link.download = filename ? filename[1] : "episode_outcome_report.pdf";
        link.textContent = "Download " + link.download;
        link.hidden = false;
        link.click();
        status.textContent = "Report created and saved under logs/reports.";
      } catch (error) {
        status.textContent = error.message;
      } finally {
        button.disabled = false;
        await pollControlStatus();
      }
    }

    document.getElementById("generateReport").addEventListener("click", generateReport);

    function updateUI(data) {
      document.getElementById("ep").textContent = data.episode;
      document.getElementById("step").textContent = data.step;
      const modeEl = document.getElementById("mode");
      modeEl.textContent = data.mode;
      modeEl.className = "badge " + data.mode;
      const infected = data.ground_truth_infected_node;
      document.getElementById("infected").textContent = infected === null ? "none" : infected;
      // Add interpretation panel
      const panel = document.querySelector('.analysis-panel');
      if (panel) panel.remove();
      document.querySelector('.container').insertAdjacentHTML('beforeend', addInterpretation(data));
    }

    // ── Graph drawing (SVG, force-directed layout cached) ───────────────────
    function drawGraph(data) {
      const svg = document.getElementById("graph");
      const { nodes, edges, agent_positions } = data;

      // Compute layout once (force-directed, simple iterative)
      if (!layout) {
        layout = {};
        nodes.forEach(n => { layout[n.id] = [Math.random() * 2 - 1, Math.random() * 2 - 1]; });
        // Simple force-directed iterations
        for (let iter = 0; iter < 50; iter++) {
          const forces = {};
          nodes.forEach(n => forces[n.id] = [0, 0]);
          // Repulsion
          for (let i = 0; i < nodes.length; i++) {
            for (let j = i + 1; j < nodes.length; j++) {
              const a = nodes[i], b = nodes[j];
              const [ax, ay] = layout[a.id];
              const [bx, by] = layout[b.id];
              const dx = ax - bx, dy = ay - by;
              const dist = Math.sqrt(dx*dx + dy*dy) || 0.01;
              const f = 0.01 / (dist * dist);
              forces[a.id][0] += dx / dist * f;
              forces[a.id][1] += dy / dist * f;
              forces[b.id][0] -= dx / dist * f;
              forces[b.id][1] -= dy / dist * f;
            }
          }
          // Attraction (edges)
          edges.forEach(e => {
            const a = layout[e.source], b = layout[e.target];
            const dx = a[0] - b[0], dy = a[1] - b[1];
            const dist = Math.sqrt(dx*dx + dy*dy) || 0.01;
            const f = 0.05 * dist;
            forces[e.source][0] -= dx / dist * f;
            forces[e.source][1] -= dy / dist * f;
            forces[e.target][0] += dx / dist * f;
            forces[e.target][1] += dy / dist * f;
          });
          // Apply
          nodes.forEach(n => {
            layout[n.id][0] += forces[n.id][0];
            layout[n.id][1] += forces[n.id][1];
          });
        }
      }

      // Clear SVG
      svg.innerHTML = "";

      // Draw edges
      edges.forEach(e => {
        const [sx, sy] = layout[e.source];
        const [tx, ty] = layout[e.target];
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", sx); line.setAttribute("y1", sy);
        line.setAttribute("x2", tx); line.setAttribute("y2", ty);
        line.setAttribute("stroke", "#3a3a5e");
        line.setAttribute("stroke-width", "0.008");
        line.setAttribute("opacity", "0.4");
        svg.appendChild(line);
      });

      // Draw nodes
      nodes.forEach(n => {
        const [x, y] = layout[n.id];
        const isInfected = n.is_infected;
        const isAgent = Object.values(agent_positions).includes(n.id);
        let fill = isInfected ? "#f39c12" : (n.integrity > 0.5 ? "#2ecc71" : "#e74c3c");
        let r = 0.045;
        let stroke = "#1a1a2e";
        let sw = 0.004;

        if (agent_positions.hunter_1 === n.id) {
          fill = "#4ecdc4"; r = 0.06; stroke = "#fff"; sw = 0.006;
        } else if (agent_positions.hunter_2 === n.id) {
          fill = "#45b7d1"; r = 0.06; stroke = "#fff"; sw = 0.006;
        } else if (agent_positions.malware === n.id) {
          fill = "#ff6b6b"; r = 0.07; stroke = "#fff"; sw = 0.006;
        }

        const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        circle.setAttribute("cx", x); circle.setAttribute("cy", y); circle.setAttribute("r", r);
        circle.setAttribute("fill", fill); circle.setAttribute("stroke", stroke); circle.setAttribute("stroke-width", sw);
        if (isInfected && !isAgent) {
          circle.setAttribute("stroke", "#f39c12"); circle.setAttribute("stroke-width", "0.01");
          circle.setAttribute("stroke-dasharray", "0.02 0.02");
        }
        svg.appendChild(circle);

        // Node index label
        const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
        text.setAttribute("x", x); text.setAttribute("y", y + 0.01);
        text.setAttribute("text-anchor", "middle");
        text.setAttribute("font-size", "0.035");
        text.setAttribute("fill", "#888");
        text.textContent = n.id;
        svg.appendChild(text);
      });
    }

    // ── Chart.js setup ──────────────────────────────────────────────────────
    function initCharts() {
      const common = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: true, labels: { color: "#aaa", font: { size: 10 } } } },
        scales: {
          x: { grid: { color: "#2a2a4a" }, ticks: { color: "#888", font: { size: 9 } } },
          y: { grid: { color: "#2a2a4a" }, ticks: { color: "#888", font: { size: 9 } } }
        }
      };

      charts.rewards = new Chart(document.getElementById("chartRewards"), {
        type: "line", data: { labels: [], datasets: [
          { label: "Hunter 1", data: [], borderColor: "#4ecdc4", fill: false, tension: 0.2, pointRadius: 0 },
          { label: "Hunter 2", data: [], borderColor: "#45b7d1", fill: false, tension: 0.2, pointRadius: 0 },
          { label: "Malware", data: [], borderColor: "#ff6b6b", fill: false, tension: 0.2, pointRadius: 0 }
        ]}, options: { ...common, plugins: { ...common.plugins, title: { display: true, text: "Reward per Episode", color: "#a0c4ff", font: { size: 11 } } } }
      });

      charts.detection = new Chart(document.getElementById("chartDetection"), {
        type: "scatter", data: { datasets: [
          { label: "Steps to Detection", data: [], borderColor: "#2ecc71", backgroundColor: "#2ecc71", pointRadius: 3, showLine: false }
        ]}, options: { ...common, plugins: { ...common.plugins, title: { display: true, text: "Detection Time (neutralized eps)", color: "#a0c4ff", font: { size: 11 } } }, scales: { ...common.scales, y: { ...common.scales.y, title: { display: true, text: "Steps", color: "#888" } } } }
      });

      charts.corruption = new Chart(document.getElementById("chartCorruption"), {
        type: "line", data: { labels: [], datasets: [
          { label: "Corruption Rate (rolling)", data: [], borderColor: "#e74c3c", fill: false, tension: 0.2, pointRadius: 0 }
        ]}, options: { ...common, plugins: { ...common.plugins, title: { display: true, text: "Corruption Rate", color: "#a0c4ff", font: { size: 11 } } }, scales: { ...common.scales, y: { ...common.scales.y, min: 0, max: 1 } } }
      });

      charts.epsilon = new Chart(document.getElementById("chartEpsilon"), {
        type: "line", data: { labels: [], datasets: [
          { label: "Hunter 1", data: [], borderColor: "#4ecdc4", fill: false, tension: 0.1, pointRadius: 0 },
          { label: "Hunter 2", data: [], borderColor: "#45b7d1", fill: false, tension: 0.1, pointRadius: 0 },
          { label: "Malware", data: [], borderColor: "#ff6b6b", fill: false, tension: 0.1, pointRadius: 0 }
        ]}, options: { ...common, plugins: { ...common.plugins, title: { display: true, text: "Epsilon Decay", color: "#a0c4ff", font: { size: 11 } } }, scales: { ...common.scales, y: { ...common.scales.y, min: 0, max: 1 } } }
      });
    }

    function updateCharts(data) {
      if (Object.keys(charts).length === 0) initCharts();

      const ep = data.episodes;
      if (!ep.length) return;

      // Rewards
      charts.rewards.data.labels = ep;
      charts.rewards.data.datasets[0].data = data.rewards_hunter_1;
      charts.rewards.data.datasets[1].data = data.rewards_hunter_2;
      charts.rewards.data.datasets[2].data = data.rewards_malware;
      charts.rewards.update("none");

      // Detection
      const detData = data.detection_episodes.map((e, i) => ({ x: e, y: data.steps_to_detection[i] }));
      charts.detection.data.datasets[0].data = detData;
      charts.detection.update("none");

      // Corruption
      charts.corruption.data.labels = ep;
      charts.corruption.data.datasets[0].data = data.corruption_rate;
      charts.corruption.update("none");

      // Epsilon
      charts.epsilon.data.labels = ep;
      charts.epsilon.data.datasets[0].data = data.eps_hunter_1;
      charts.epsilon.data.datasets[1].data = data.eps_hunter_2;
      charts.epsilon.data.datasets[2].data = data.eps_malware;
      charts.epsilon.update("none");
    }

    // ── Interpretation panel ──────────────────────────────────────────────
    function addInterpretation(data) {
      const analysis = document.createElement('details');
      analysis.className = 'analysis-panel';

      const episode = data.episode;
      const step = data.step;
      const mode = data.mode;

      let content = '';
      if (mode === 'training') {
        const neut = data.outcomes && data.outcomes.neutralized ? data.outcomes.neutralized : '?';
        const cor = data.outcomes && data.outcomes.corrupted ? data.outcomes.corrupted : '?';
        const timeout = data.outcomes && data.outcomes.timeout ? data.outcomes.timeout : '?';
        const total = neut + cor + timeout;
        const neutPct = total > 0 ? Math.round(100 * neut / total) : '?';
        const corPct = total > 0 ? Math.round(100 * cor / total) : '?';
        const timeoutPct = total > 0 ? Math.round(100 * timeout / total) : '?';

        content = `
          <h3>Training Episode Analysis</h3>
          <div class="metric-info">
            <div class="metric-title">Outcome Breakdown</div>
            <div class="metric-info"><span class="metric-title">Neutralized:</span> <span>${neut} (${neutPct}%)</span></div>
            <div class="metric-info"><span class="metric-title">Corrupted:</span> <span>${cor} (${corPct}%)</span></div>
            <div class="metric-info"><span class="metric-title">Timeout:</span> <span>${timeout} (${timeoutPct}%)</span></div>
          </div>

          <div class="metric-info" style="margin-top: 12px;">
            <div class="metric-title">Analysis</div>
            <p>The hunters ${neut > 0 ? 'successfully neutralized' : 'have not yet neutralized'} the malware in this episode. ${neut > 0 ? 'The detection time was ' + step + ' steps.' : 'The malware survived the full episode.'}</p>
          </div>`;
      } else if (mode === 'frozen') {
        content = `
          <h3>Frozen Demo Analysis</h3>
          <div class="metric-info">
            <div class="metric-title">Mode: Frozen (Inference Only)</div>
            <p>The agents are acting purely on their learned policy with epsilon=0.0. No weight updates are occurring during this run.</p>
          </div>`;
      } else if (mode === 'learning') {
        content = `
          <h3>Learning Demo Analysis</h3>
          <div class="metric-info">
            <div class="metric-title">Mode: Learning (Continued Training)</div>
            <p>The agents continue to call train_step() during observation. Epsilon values are visible in the Epsilon chart and may decay throughout the run.</p>
          </div>`;
      }

      analysis.innerHTML = content;
      // Add clickable summary
      const summary = document.createElement('summary');
      summary.textContent = mode.charAt(0).toUpperCase() + mode.slice(1) + ' Mode';
      summary.style.cursor = 'pointer';
      summary.style.color = '#aaa';
      summary.style.fontSize = '0.8rem';
      summary.style.marginTop = '12px';
      analysis.insertBefore(summary, analysis.firstChild);

      return analysis.outerHTML;
    }

    // ── Start polling ────────────────────────────────────────────────────────
    setInterval(pollState, {{ poll_ms }});
    setInterval(pollMetrics, 3000);
    setInterval(pollControlStatus, 1000);
    pollState();
    pollMetrics();
    pollControlStatus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    import sys

    sys.modules.setdefault("dashboard", sys.modules[__name__])
    run_server()