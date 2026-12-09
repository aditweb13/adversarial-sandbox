"""Tests for dashboard.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest


class TestDashboard:
    """Tests for the web dashboard."""

    def test_state_endpoint_is_read_only(self):
        """Dashboard's /state endpoint handler never calls mutating methods."""
        from dashboard import app, dashboard_state

        with app.test_client() as client:
            # Mock the environment
            import environment
            from unittest.mock import MagicMock, patch

            # Create a mock graph
            mock_graph = MagicMock()
            mock_graph.nodes.return_value = [0, 1, 2]
            mock_graph.edges.return_value = [(0, 1), (1, 2)]

            mock_node_states = {
                0: MagicMock(integrity=1.0, visibility=0.5, node_type=0, is_infected=False),
                1: MagicMock(integrity=0.8, visibility=0.3, node_type=1, is_infected=True),
                2: MagicMock(integrity=0.9, visibility=0.7, node_type=2, is_infected=False),
            }
            mock_graph.nodes.__getitem__ = lambda self, n: {"state": mock_node_states[n]}

            # Update dashboard state (this is the write path)
            dashboard_state.update(
                episode=1,
                step=5,
                mode="training",
                graph=mock_graph,
                agent_positions={"hunter_1": 0, "hunter_2": 1, "malware": 2},
                ground_truth_infected_node=1,
                node_states=mock_node_states,
            )

            # Now hit the /state endpoint - this should only READ
            with patch.object(environment, 'SandboxEnv') as mock_env_class:
                mock_env_class.return_value.step = MagicMock()
                mock_env_class.return_value.reset = MagicMock()

                response = client.get("/state")
                assert response.status_code == 200

                data = json.loads(response.data)
                assert "episode" in data
                assert "step" in data
                assert "nodes" in data
                assert "edges" in data
                assert "agent_positions" in data
                assert "ground_truth_infected_node" in data

                # Verify the mutating methods were NOT called
                mock_env_class.return_value.step.assert_not_called()
                mock_env_class.return_value.reset.assert_not_called()

        print("[PASS] /state endpoint is read-only")

    def test_state_endpoint_returns_valid_json(self):
        """/state endpoint returns valid JSON with expected fields."""
        from dashboard import app, dashboard_state

        with app.test_client() as client:
            # Setup test data
            import networkx as nx
            from environment import NodeState

            g = nx.Graph()
            g.add_edges_from([(0, 1), (1, 2), (2, 3)])
            for n in g.nodes():
                g.nodes[n]["state"] = NodeState(
                    integrity=1.0, visibility=0.5, node_type=0, is_infected=(n == 2)
                )

            dashboard_state.update(
                episode=5,
                step=10,
                mode="frozen",
                graph=g,
                agent_positions={"hunter_1": 0, "hunter_2": 3, "malware": 2},
                ground_truth_infected_node=2,
                node_states={n: g.nodes[n]["state"] for n in g.nodes()},
            )

            response = client.get("/state")
            assert response.status_code == 200
            assert response.content_type == "application/json"

            data = json.loads(response.data)

            # Check all required fields
            assert data["episode"] == 5
            assert data["step"] == 10
            assert data["mode"] == "frozen"
            assert len(data["nodes"]) == 4
            assert len(data["edges"]) == 3
            assert data["agent_positions"]["malware"] == 2
            assert data["ground_truth_infected_node"] == 2

            # Check node structure
            for node in data["nodes"]:
                assert "id" in node
                assert "integrity" in node
                assert "visibility" in node
                assert "node_type" in node
                assert "is_infected" in node

        print("[PASS] /state endpoint returns valid JSON")

    def test_metrics_endpoint_returns_valid_json(self, tmp_path):
        """/metrics endpoint returns correctly shaped JSON arrays."""
        from dashboard import app, _read_episodes_log

        with app.test_client() as client:
            # Temporarily change the log path by writing to the actual logs directory
            # and restoring after
            logs_dir = Path("logs")
            logs_dir.mkdir(exist_ok=True)
            episodes_file = logs_dir / "episodes.jsonl"

            # Backup existing file
            backup_file = None
            if episodes_file.exists():
                backup_file = logs_dir / "episodes.jsonl.bak"
                episodes_file.rename(backup_file)

            try:
                # Write synthetic data
                episodes = [
                    {"episode": 0, "outcome": "neutralized", "total_rewards": {"hunter_1": 1.0, "hunter_2": 2.0, "malware": -1.0}, "duration_steps": 10, "epsilon_values": {"hunter_1": 0.9, "hunter_2": 0.9, "malware": 0.9}},
                    {"episode": 1, "outcome": "timeout", "total_rewards": {"hunter_1": -0.5, "hunter_2": -0.5, "malware": 0.5}, "duration_steps": 200, "epsilon_values": {"hunter_1": 0.85, "hunter_2": 0.85, "malware": 0.85}},
                    {"episode": 2, "outcome": "corrupted", "total_rewards": {"hunter_1": -2.0, "hunter_2": -2.0, "malware": 5.0}, "duration_steps": 15, "epsilon_values": {"hunter_1": 0.8, "hunter_2": 0.8, "malware": 0.8}},
                ]
                with open(episodes_file, "w") as f:
                    for ep in episodes:
                        f.write(json.dumps(ep) + "\n")

                response = client.get("/metrics")
                assert response.status_code == 200
                assert response.content_type == "application/json"

                data = json.loads(response.data)

                # Check all required arrays
                assert "episodes" in data
                assert "rewards_hunter_1" in data
                assert "rewards_hunter_2" in data
                assert "rewards_malware" in data
                assert "steps_to_detection" in data
                assert "detection_episodes" in data
                assert "corruption_rate" in data
                assert "eps_hunter_1" in data
                assert "eps_hunter_2" in data
                assert "eps_malware" in data

                # Check shapes match
                n = len(episodes)
                assert len(data["episodes"]) == n
                assert len(data["rewards_hunter_1"]) == n
                assert len(data["rewards_hunter_2"]) == n
                assert len(data["rewards_malware"]) == n
                assert len(data["eps_hunter_1"]) == n
                assert len(data["eps_hunter_2"]) == n
                assert len(data["eps_malware"]) == n
                assert len(data["corruption_rate"]) == n

                # Check values
                assert data["episodes"] == [0, 1, 2]
                assert data["rewards_hunter_1"] == [1.0, -0.5, -2.0]
                assert data["steps_to_detection"] == [10, None, None]
                assert data["detection_episodes"] == [0]
                assert data["corruption_rate"][-1] == pytest.approx(1/3)

            finally:
                # Restore backup
                if episodes_file.exists():
                    episodes_file.unlink()
                if backup_file and backup_file.exists():
                    backup_file.rename(episodes_file)

        print("[PASS] /metrics endpoint returns valid JSON")

    def test_dashboard_does_not_block_training(self, tmp_path, monkeypatch):
        """Dashboard server doesn't meaningfully slow down training."""
        # Run a quick training with and without dashboard, compare times
        import checkpoint_utils
        import train

        checkpoint_dir = tmp_path / "checkpoints"
        (tmp_path / "logs").mkdir()
        checkpoint_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(checkpoint_utils, "CHECKPOINT_DIR", checkpoint_dir)

        # Without dashboard
        train.config.NUM_EPISODES = 10
        train.config.SAVE_CHECKPOINT_EVERY = 100
        train.config.LIVE_RENDER_EVERY_N_EPISODES = 0

        start = time.time()
        train.main(num_episodes=10, enable_dashboard=False)
        time_without = time.time() - start

        # With dashboard flag enabled (but no actual server running)
        train.config.NUM_EPISODES = 10
        train.config.SAVE_CHECKPOINT_EVERY = 100
        train.config.LIVE_RENDER_EVERY_N_EPISODES = 0

        start = time.time()
        train.main(num_episodes=10, enable_dashboard=True)
        time_with = time.time() - start

        # Should be within 2x (loose check for gross blocking bugs)
        ratio = time_with / time_without if time_without > 0 else 1
        assert ratio < 2.0, f"Training slowed down too much: {ratio:.2f}x"

        print(f"[PASS] Dashboard overhead check: {time_without:.1f}s vs {time_with:.1f}s (ratio: {ratio:.2f})")

    def test_dashboard_survives_being_stopped(self, tmp_path, monkeypatch):
        """Training outcomes identical with/without dashboard enabled (same seed)."""
        import checkpoint_utils
        import train

        checkpoint_dir = tmp_path / "checkpoints"
        (tmp_path / "logs").mkdir()
        checkpoint_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(checkpoint_utils, "CHECKPOINT_DIR", checkpoint_dir)

        # Run 1: without dashboard
        train.config.NUM_EPISODES = 5
        train.config.SAVE_CHECKPOINT_EVERY = 100
        train.config.LIVE_RENDER_EVERY_N_EPISODES = 0

        # Clear checkpoints and logs
        for f in Path("checkpoints").glob("*.pt"): f.unlink(missing_ok=True)
        for f in Path("logs").glob("*.jsonl"): f.unlink(missing_ok=True)

        rewards_1 = []
        from observer import Observer
        obs1 = Observer()
        orig_log = obs1.log_episode_summary
        def capture1(ep, outcome, total_rewards, *args, **kwargs):
            rewards_1.append(total_rewards)
            return orig_log(ep, outcome, total_rewards, *args, **kwargs)
        obs1.log_episode_summary = capture1

        train.config.seed_everything(12345)
        # We need to monkey-patch Observer in train module
        import train as train_module
        monkeypatch.setattr(train_module, "Observer", lambda *a, **kw: obs1)
        train.main(num_episodes=5, enable_dashboard=False)

        # Run 2: with dashboard flag (but no actual server)
        for f in Path("checkpoints").glob("*.pt"): f.unlink(missing_ok=True)
        for f in Path("logs").glob("*.jsonl"): f.unlink(missing_ok=True)

        rewards_2 = []
        obs2 = Observer()
        orig_log2 = obs2.log_episode_summary
        def capture2(ep, outcome, total_rewards, *args, **kwargs):
            rewards_2.append(total_rewards)
            return orig_log2(ep, outcome, total_rewards, *args, **kwargs)
        obs2.log_episode_summary = capture2

        monkeypatch.setattr(train_module, "Observer", lambda *a, **kw: obs2)
        train.config.seed_everything(12345)
        train.main(num_episodes=5, enable_dashboard=True)

        # Compare rewards
        assert len(rewards_1) == len(rewards_2), "Different number of episodes"
        for i, (r1, r2) in enumerate(zip(rewards_1, rewards_2)):
            for agent in ("hunter_1", "hunter_2", "malware"):
                v1 = r1.get(agent, 0)
                v2 = r2.get(agent, 0)
                assert abs(v1 - v2) < 1e-6, f"Episode {i}, {agent}: {v1} != {v2} (dashboard affected outcomes)"

        print("[PASS] Dashboard doesn't affect training outcomes (passivity)")

    def test_dashboard_html_served(self):
        """Root endpoint serves the dashboard HTML page."""
        from dashboard import app

        with app.test_client() as client:
            response = client.get("/")
            assert response.status_code == 200
            assert "text/html" in response.content_type
            html = response.data.decode("utf-8")
            assert "MARL Sandbox Dashboard" in html
            assert "chartRewards" in html
            assert "chartDetection" in html
            assert "chartCorruption" in html
            assert "chartEpsilon" in html
            assert 'data-mode="learning"' in html
            assert 'id="stopDemo"' in html
            assert 'id="episodeLimit"' in html
            assert 'id="reportLimit"' in html
            assert 'id="generateReport"' in html
            assert 'max="10000"' in html
            assert "setInterval(pollState, 1000);" in html

        print("[PASS] Dashboard HTML served correctly")

    def test_dashboard_control_rejects_invalid_mode(self):
        """Only supported demo modes can be started from the dashboard."""
        from dashboard import app

        with app.test_client() as client:
            response = client.post("/control/start", json={"mode": "unknown"})
            assert response.status_code == 400
            assert response.get_json()["error"] == "Choose either frozen or learning mode."

    @pytest.mark.parametrize("episodes", [0, -1, 10001, 1.5, True, "2", None])
    def test_dashboard_control_rejects_invalid_episode_limits(self, episodes):
        """Episode limits must be bounded positive JSON integers."""
        from dashboard import app

        with app.test_client() as client:
            response = client.post(
                "/control/start",
                json={"mode": "learning", "episodes": episodes},
            )
            assert response.status_code == 400
            assert "Episode limit must be an integer" in response.get_json()["error"]

    def test_report_endpoint_generates_and_saves_pdf(self, tmp_path, monkeypatch):
        """Report requests return a PDF and persist it below logs/reports."""
        from dashboard import app

        monkeypatch.chdir(tmp_path)
        logs_dir = Path("logs")
        logs_dir.mkdir()
        records = [
            {"episode": index, "outcome": outcome, "duration_steps": duration,
             "total_rewards": {"hunter_1": 1.0, "hunter_2": 0.5, "malware": -1.0},
             "epsilon_values": {"hunter_1": 0.5, "hunter_2": 0.5, "malware": 0.5}}
            for index, outcome, duration in [
                (10, "neutralized", 4),
                (11, "timeout", 200),
                (12, "corrupted", 20),
            ]
        ]
        with (logs_dir / "episodes.jsonl").open("w", encoding="utf-8") as log:
            for record in records:
                log.write(json.dumps(record) + "\n")

        with app.test_client() as client:
            response = client.post("/reports/generate", json={"episodes": 2})

        assert response.status_code == 200
        assert response.mimetype == "application/pdf"
        assert response.data.startswith(b"%PDF-")
        filename = response.headers["Content-Disposition"].split("filename=")[1].strip('"')
        saved_report = logs_dir / "reports" / filename
        assert saved_report.is_file()
        assert saved_report.read_bytes().startswith(b"%PDF-")

    def test_report_endpoint_rejects_requests_during_demo(self):
        """Reports are generated only after a controlled demo reaches a boundary."""
        import dashboard

        with dashboard._control_lock:
            dashboard._control_state["running"] = True
        try:
            with dashboard.app.test_client() as client:
                response = client.post("/reports/generate", json={"episodes": 1})
            assert response.status_code == 409
            assert "Wait for the current demo to finish" in response.get_json()["error"]
        finally:
            with dashboard._control_lock:
                dashboard._control_state["running"] = False

    def test_report_endpoint_rejects_invalid_episode_limit(self):
        from dashboard import app

        with app.test_client() as client:
            response = client.post("/reports/generate", json={"episodes": 0})

        assert response.status_code == 400
        assert "Choose 1 to 10000" in response.get_json()["error"]

    def test_learning_dashboard_run_stops_at_episode_boundary(self, monkeypatch):
        """A stop request still finishes the active episode, then exits early."""
        import dashboard
        import config
        import observer
        import run_demo
        import train

        class FakeAgent:
            def __init__(self):
                self.epsilon = config.EPSILON_START

        agents = [FakeAgent(), FakeAgent(), FakeAgent()]
        stop_event = threading.Event()
        calls = []

        def fake_run_one_episode(**kwargs):
            calls.append(kwargs)
            stop_event.set()
            return "neutralized", {}, 1

        monkeypatch.setattr(config, "seed_everything", lambda: None)
        monkeypatch.setattr(dashboard, "_read_episodes_log", lambda: {"episodes": []})
        monkeypatch.setattr(run_demo, "load_agents", lambda checkpoint_episode: tuple(agents))
        monkeypatch.setattr(train, "run_one_episode", fake_run_one_episode)
        monkeypatch.setattr(observer, "Observer", lambda: object())

        dashboard._run_controlled_demo("frozen", stop_event, max_episodes=5)

        assert len(calls) == 1
        assert calls[0]["train"] is False
        assert dashboard._control_state["status"] == "stopped"
        assert dashboard._control_state["episode"] == 1

    def test_learning_dashboard_run_trains_and_saves_checkpoints(self, monkeypatch, tmp_path):
        """Learning dashboard sessions train agents and persist each completed episode."""
        import dashboard
        import checkpoint_utils
        import config
        import observer
        import run_demo
        import train

        class FakeAgent:
            def __init__(self, name):
                self.name = name
                self.epsilon = config.EPSILON_START
                self.decayed = []
                self.saved = []

            def decay_epsilon(self, episode):
                self.decayed.append(episode)

            def save(self, path):
                self.saved.append(path)

        agents = [FakeAgent("hunter_1"), FakeAgent("hunter_2"), FakeAgent("malware")]
        for agent in agents:
            agent.epsilon = 0.525
        stop_event = threading.Event()
        calls = []

        def fake_run_one_episode(**kwargs):
            calls.append(kwargs)
            return "neutralized", {}, 1

        monkeypatch.setattr(config, "seed_everything", lambda: None)
        monkeypatch.setattr(dashboard, "_read_episodes_log", lambda: {"episodes": []})
        monkeypatch.setattr(run_demo, "load_agents", lambda checkpoint_episode: tuple(agents))
        monkeypatch.setattr(train, "run_one_episode", fake_run_one_episode)
        monkeypatch.setattr(observer, "Observer", lambda: object())
        monkeypatch.setattr(
            checkpoint_utils,
            "checkpoint_path",
            lambda name: tmp_path / (name + ".pt"),
        )

        dashboard._run_controlled_demo("learning", stop_event, max_episodes=2)

        assert len(calls) == 2
        assert all(call["train"] is True for call in calls)
        assert all(call["dashboard_mode"] == "learning" for call in calls)
        assert [call["episode"] for call in calls] == [0, 1]
        expected_decay_episode = round(
            (config.EPSILON_START - 0.525)
            / (config.EPSILON_START - config.EPSILON_END)
            * config.EPSILON_DECAY_EPISODES
        )
        assert [agent.decayed for agent in agents] == [
            [expected_decay_episode, expected_decay_episode + 1],
            [expected_decay_episode, expected_decay_episode + 1],
            [expected_decay_episode, expected_decay_episode + 1],
        ]
        assert [agent.saved for agent in agents] == [
            [str(tmp_path / "hunter_1.pt"), str(tmp_path / "hunter_1.pt")],
            [str(tmp_path / "hunter_2.pt"), str(tmp_path / "hunter_2.pt")],
            [str(tmp_path / "malware.pt"), str(tmp_path / "malware.pt")],
        ]
        assert dashboard._control_state["status"] == "completed"
        assert dashboard._control_state["episode"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])