"""Tests for multi-turn VLM chat, pick-and-place planning, standalone runtime, and Web Console APIs."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rebot_vlm_tactile_grasp import (
    CandidateObject,
    ChatMessage,
    GraspMemoryStore,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
)
from rebot_vlm_tactile_grasp.backends.openai_compat import OpenAICompatBackend
from rebot_vlm_tactile_grasp.web import RobotHub, create_app


def test_multiturn_chat_inspect_pick_and_place_and_refinement(tmp_path: Path):
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    mem = GraspMemoryStore(tmp_path / "mem.json", enabled=True)
    pipe = VLMTactileGraspPipeline(cfg, memory=mem)

    img = np.full((240, 320, 3), 200, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "paper coffee cup", 0.94, (40, 50, 120, 190), width_cm=7.0, height_cm=9.5),
        CandidateObject(1, "silver plate", 0.96, (180, 110, 290, 200), width_cm=15.0, height_cm=2.0),
    ]

    # Turn 1: pure visual inspection (no robot motion)
    t1 = pipe.plan_chat_turn(img, "看看桌子上有哪些物体？", candidates=candidates)
    assert t1.action_plan.action == "chat"
    assert t1.action_plan.requires_confirmation is False
    assert t1.grasp_plan is None
    assert "paper coffee cup" in t1.action_plan.reply

    history = [
        ChatMessage("user", "看看桌子上有哪些物体？"),
        ChatMessage("assistant", t1.action_plan.reply),
    ]

    # Turn 2: pick_and_place paper cup onto silver plate
    t2 = pipe.plan_chat_turn(img, "把纸杯轻轻抓起来放到盘子里", history=history, candidates=candidates)
    assert t2.action_plan.action == "pick_and_place"
    assert t2.action_plan.requires_confirmation is True
    assert t2.grasp_plan is not None
    assert t2.grasp_plan.policy_plan.preset_name == "fragile"
    assert t2.grasp_plan.policy_plan.grasp_strategy == "upright_side_grasp"
    assert t2.place_candidate is not None
    assert t2.place_candidate.label == "silver plate"

    history.extend([
        ChatMessage("user", "把纸杯轻轻抓起来放到盘子里"),
        ChatMessage("assistant", t2.action_plan.reply),
    ])

    # Turn 3: follow-up refinement ("力度再轻一点") inherits target from conversation history
    t3 = pipe.plan_chat_turn(img, "力度再轻一点", history=history, candidates=candidates)
    assert t3.action_plan.action == "grasp"
    assert t3.grasp_plan is not None
    assert t3.grasp_plan.assessment.force_multiplier < 1.0
    assert t3.grasp_plan.policy_plan.target_force < t2.grasp_plan.policy_plan.target_force


def test_openai_compat_chat_plan_sends_multiturn_history():
    captured_payloads = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(body)
            reply_obj = {
                "action": "pick_and_place",
                "reply": "好的，我将轻轻抓起纸杯放到银色盘子里。",
                "selected_candidate_id": 0,
                "target_name": "paper coffee cup",
                "material": "thin paper",
                "fragility_score": 4,
                "estimated_stiffness": "soft",
                "surface_friction": "normal",
                "estimated_weight_g": 20,
                "contents_uncertain": True,
                "recommended_preset": "fragile",
                "force_multiplier": 1.0,
                "grasp_strategy": "upright_side_grasp",
                "confidence": 0.92,
                "reasoning": "Thin paper cup -> fragile side grasp",
                "place_candidate_id": 1,
                "place_target_name": "silver plate",
                "place_offset_xyz_m": None,
            }
            resp = json.dumps({"choices": [{"message": {"content": json.dumps(reply_obj)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cfg = VLMGraspConfig.from_yaml(backend_override="local", base_url_override=f"http://127.0.0.1:{port}/v1")
        backend = OpenAICompatBackend(cfg.get_backend_config("local"))
        img = np.full((120, 160, 3), 180, dtype=np.uint8)
        plan = backend.chat_plan(
            img,
            "放到盘子里",
            history=[
                ChatMessage("user", "看看桌子上有什么"),
                ChatMessage("assistant", "有纸杯和银色盘子"),
            ],
            candidates=[
                CandidateObject(0, "paper coffee cup", 0.95),
                CandidateObject(1, "silver plate", 0.96),
            ],
        )
        assert plan.action == "pick_and_place"
        assert plan.place_candidate_id == 1
        assert plan.assessment is not None and plan.assessment.recommended_preset == "fragile"
        assert len(captured_payloads) == 1
        msgs = captured_payloads[0]["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[1] == {"role": "user", "content": "看看桌子上有什么"}
        assert msgs[2] == {"role": "assistant", "content": "有纸杯和银色盘子"}
        assert msgs[3]["role"] == "user"
    finally:
        srv.shutdown()


def test_web_console_mock_streams_chat_and_pick_and_place(tmp_path: Path):
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.memory.path = str(tmp_path / "web_mem.json")
    cfg.web.stream_fps = 20.0

    hub = RobotHub(cfg, mock_hardware=True, dry_run=False, require_confirmation=True)
    hub.start()
    try:
        # Wait briefly for the first RGB / Depth / Tactile JPEG frames
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if hub.get_jpeg("rgb") and hub.get_jpeg("depth") and hub.get_jpeg("tactile"):
                break
            time.sleep(0.05)

        app = create_app(hub)
        client = app.test_client()

        # 1) Index page & 3 live image snapshots
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "reBot VLM Tactile Studio" in r_idx.get_data(as_text=True)

        for snap in ("rgb", "depth", "tactile", "pointcloud"):
            r_snap = client.get(f"/snapshot/{snap}.jpg")
            assert r_snap.status_code == 200
            assert r_snap.mimetype == "image/jpeg"
            assert r_snap.data[:2] == b"\xff\xd8"  # Valid JPEG header

        # On-demand 3D point cloud refresh endpoint
        r_pc = client.post("/api/pointcloud/refresh")
        assert r_pc.status_code == 200
        assert r_pc.get_json()["pointcloud_meta"]["points"] > 100

        # 2) Telemetry state endpoint
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.get_json()
        assert st["mock_hardware"] is True
        assert "x" in st["tcp_pose"] and "pitch_deg" in st["tcp_pose"]
        assert len(st["joints_deg"]) == 6
        assert len(st["detections"]) == 3

        # 3) Multi-turn chat: ask -> propose pick_and_place -> approve -> execute!
        r_c1 = client.post("/api/chat", json={"message": "看看桌子上有什么"})
        assert r_c1.status_code == 200
        assert r_c1.get_json()["action"] == "chat"

        r_c2 = client.post("/api/chat", json={"message": "把纸杯轻轻抓起来放到盘子里"})
        assert r_c2.status_code == 200
        c2 = r_c2.get_json()
        assert c2["action"] == "pick_and_place"
        plan_id = c2["plan_id"]
        assert plan_id is not None
        planned = c2["state"]["pending_plan"]["planned_poses"]
        assert "grasp" in planned and "place" in planned

        r_ok = client.post("/api/plan/approve", json={"plan_id": plan_id})
        assert r_ok.status_code == 200

        # Wait for mock motion worker to finish
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = client.get("/api/state").get_json()
            if not cur["busy"] and cur["pending_plan"]["status"] == "completed":
                break
            time.sleep(0.05)

        final_st = client.get("/api/state").get_json()
        assert final_st["pending_plan"]["status"] == "completed"
        assert any("已完成抓取并放置" in m["content"] for m in final_st["chat_history"])

        # 4) Settings & direct Safe-Home
        r_set = client.post("/api/settings", json={"dry_run": True, "preset": "soft"})
        assert r_set.status_code == 200
        assert r_set.get_json()["dry_run"] is True
        assert r_set.get_json()["preset"] == "soft"

        r_home = client.post("/api/robot/action", json={"action": "safe_home"})
        assert r_home.status_code == 200
    finally:
        hub.shutdown()


def test_assessment_parses_noisy_vlm_string_fields():
    from rebot_vlm_tactile_grasp import PhysicalGraspAssessment

    a = PhysicalGraspAssessment.from_dict(
        {
            "selected_candidate_id": "#0",
            "target_name": "paper coffee cup",
            "material": "thin paper",
            "fragility_score": "soft",
            "estimated_stiffness": "very_soft",
            "surface_friction": "normal",
            "estimated_weight_g": "45g",
            "contents_uncertain": True,
            "recommended_preset": "fragile",
            "force_multiplier": "0.95",
            "grasp_strategy": "upright_side_grasp",
            "confidence": "high",
            "reasoning": "noisy string fields test",
        }
    )
    assert a.selected_candidate_id == 0
    assert a.fragility_score == 3
    assert a.estimated_weight_g == 45.0
    assert a.force_multiplier == 0.95
    assert a.confidence == 0.9


def test_explicit_lighter_command_overrides_heavy_memory_and_matches_cn_container(tmp_path: Path):
    from rebot_vlm_tactile_grasp import GraspMemoryEntry

    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    mem = GraspMemoryStore(tmp_path / "override_mem.json", enabled=True)
    mem.record(
        GraspMemoryEntry(
            timestamp="2026-12-04 21:53:50",
            object_key="toy",
            target_name="toy",
            material="plush",
            initial_preset="soft",
            final_preset="heavy",
            grasp_strategy="top_down",
            success=True,
            final_force=3100.0,
            peak_taxel=600.0,
            slipped=True,
            escalations=2,
        )
    )
    pipe = VLMTactileGraspPipeline(cfg, memory=mem)
    img = np.full((240, 320, 3), 200, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "cup", 0.95, (40, 60, 120, 180)),
        CandidateObject(1, "toy", 0.92, (190, 90, 260, 180)),
    ]

    # 1) Explicit "力度再轻一点" must NOT be overridden back up to `heavy` by old memory!
    t_light = pipe.plan_chat_turn(img, "力度再轻一点抓取玩具", candidates=candidates)
    assert t_light.grasp_plan is not None
    assert t_light.grasp_plan.policy_plan.memory_applied is False
    assert t_light.grasp_plan.policy_plan.preset_name != "heavy"
    assert t_light.grasp_plan.policy_plan.target_force < 2000.0

    # 2) Chinese destination "把玩具放到纸杯中" should match English YOLO label `#0 cup`
    t_place = pipe.plan_chat_turn(
        img,
        "把玩具放到纸杯中",
        candidates=candidates,
        robot_status={"holding": True, "held_object": "toy"},
    )
    assert t_place.action_plan.action == "place"
    assert t_place.place_candidate is not None
    assert t_place.place_candidate.candidate_id == 0
    assert t_place.place_candidate.label == "cup"


def test_real_dual_tactile_reading_updates_hub_heatmap_and_live_anygrasp_view(tmp_path: Path):
    """Regression test: real `DualTactileReading` (`corrected` + `left_features`) must populate tactile heatmap."""
    from rebot_tactile import DualTactileReading, FingerFeatures, TactileFrame

    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.memory.path = str(tmp_path / "tac_reg_mem.json")
    hub = RobotHub(cfg, mock_hardware=False)

    l_arr = np.zeros((4, 8), dtype=np.float32)
    r_arr = np.zeros((4, 8), dtype=np.float32)
    l_arr[1, 2] = 185.0
    l_arr[2, 2] = 115.0
    r_arr[1, 3] = 220.0
    rd = DualTactileReading(
        left=TactileFrame(raw=l_arr, corrected=l_arr, timestamp=1.0, seq=1),
        right=TactileFrame(raw=r_arr, corrected=r_arr, timestamp=1.0, seq=1),
        left_features=FingerFeatures(300.0, 185.0, 2, 1.5, 2.0, True, 1.0),
        right_features=FingerFeatures(220.0, 220.0, 1, 1.0, 3.0, True, 1.0),
        timestamp=1.0,
    )

    fake_driver = SimpleNamespace(
        get_gripper_state=lambda: (3.2, 0.0, -0.35),
        is_holding=lambda: True,
        latest_tactile_reading=rd,
        grasp_config=SimpleNamespace(preset_name="soft"),
        _controller=SimpleNamespace(last_slip_recovered=False),
        _adapter=SimpleNamespace(get_state=lambda: SimpleNamespace(position_mm=58.2)),
    )
    hub._robot = SimpleNamespace(
        get_tcp_pose=lambda: np.eye(4, dtype=np.float64),
        arm=SimpleNamespace(get_state=lambda request_feedback=False: (np.zeros(6), np.zeros(6), np.zeros(6))),
        n_joints=6,
        grasp_driver=fake_driver,
    )

    hub._refresh_robot_and_tactile_telemetry()
    assert hub._tactile_state["left_force"] == 300.0
    assert hub._tactile_state["right_force"] == 220.0
    assert hub._tactile_state["total_force"] == 520.0
    assert hub._tactile_state["peak_taxel"] == 220.0
    assert hub._tactile_state["left_matrix"][1][2] == 185.0
    assert hub._tactile_state["right_matrix"][1][3] == 220.0
    assert hub._tactile_err_logged is False

    # Also verify live mock hub populates live candidate grippers and supports orbit view API
    mock_hub = RobotHub(cfg, mock_hardware=True)
    mock_hub.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = mock_hub.get_public_state()
            if st["pointcloud_meta"].get("grippers", 0) >= 6:
                break
            time.sleep(0.1)
        st = mock_hub.get_public_state()
        assert st["pointcloud_meta"]["grippers"] >= 6

        app = create_app(mock_hub)
        client = app.test_client()
        r_view = client.post("/api/pointcloud/view", json={"yaw_delta_deg": -20})
        assert r_view.status_code == 200
        assert r_view.get_json()["pointcloud_meta"]["yaw_deg"] == -44.0
    finally:
        mock_hub.shutdown()
