"""Tests for 1-line backend switching, OpenAI-compatible HTTP client (local/DashScope), and Gemini client."""

from __future__ import annotations

import http.server
import json
import threading
import types

import numpy as np
import pytest

from rebot_vlm_tactile_grasp import (
    CandidateObject,
    GeminiBackend,
    MockVLMBackend,
    OpenAICompatBackend,
    VLMGraspConfig,
    create_vlm_backend,
    extract_json_object,
)


def test_default_yaml_loads_all_three_real_backends_and_mock():
    cfg = VLMGraspConfig.from_yaml()
    assert cfg.active_backend == "local"
    assert set(cfg.backends.keys()) == {"local", "dashscope", "gemini", "mock"}

    assert isinstance(create_vlm_backend(cfg, backend_name="local"), OpenAICompatBackend)
    assert isinstance(create_vlm_backend(cfg, backend_name="dashscope"), OpenAICompatBackend)
    assert isinstance(create_vlm_backend(cfg, backend_name="gemini"), GeminiBackend)
    assert isinstance(create_vlm_backend(cfg, backend_name="mock"), MockVLMBackend)

    assert "Qwen3-VL-32B" in cfg.get_backend_config("local").model
    assert cfg.get_backend_config("gemini").model == "gemini-4-hydrogen"


def test_extract_json_strips_qwen3_think_tags_and_fences():
    raw = (
        "<think>Paper cup is hollow and thin-walled, pick fragile + side grasp.</think>\n"
        "```json\n"
        '{"target_name": "paper cup", "recommended_preset": "fragile", "fragility_score": 4}\n'
        "```"
    )
    obj = extract_json_object(raw)
    assert obj["target_name"] == "paper cup"
    assert obj["recommended_preset"] == "fragile"


def test_openai_compat_backend_local_http_roundtrip_and_400_retry():
    received_payloads = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "Qwen/Qwen3-VL-32B-Instruct-AWQ"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(payload)

            # First call simulates a server that rejects chat_template_kwargs with HTTP 400 -> client must retry cleanly!
            if "chat_template_kwargs" in payload:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "unsupported field"}')
                return

            reply_json = {
                "selected_candidate_id": 0,
                "target_name": "light blue paper cup",
                "material": "thin paper",
                "fragility_score": 4,
                "estimated_stiffness": "soft",
                "surface_friction": "normal",
                "estimated_weight_g": 22,
                "contents_uncertain": True,
                "recommended_preset": "fragile",
                "force_multiplier": 0.95,
                "grasp_strategy": "upright_side_grasp",
                "confidence": 0.93,
                "reasoning": "Thin hollow paper cup should be grasped from the side at low force.",
            }
            resp = {
                "choices": [
                    {
                        "message": {
                            "content": f"<think>reasoning</think>\n{json.dumps(reply_json)}"
                        }
                    }
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = VLMGraspConfig.from_yaml(
            backend_override="local",
            base_url_override=f"http://127.0.0.1:{port}/v1",
        )
        backend = create_vlm_backend(cfg)
        ok, msg = backend.health_check()
        assert ok is True
        assert "Qwen3-VL-32B" in msg

        img = np.full((240, 320, 3), 200, dtype=np.uint8)
        cands = [CandidateObject(0, "paper cup", 0.95, (40, 40, 140, 180), width_cm=7.0, height_cm=9.5)]
        assessment = backend.analyze_scene(img, "轻轻抓起纸杯", candidates=cands)

        assert len(received_payloads) == 2  # initial + clean fallback retry
        assert assessment.selected_candidate_id == 0
        assert assessment.recommended_preset == "fragile"
        assert assessment.grasp_strategy == "upright_side_grasp"
        assert assessment.raw_backend == "local"
    finally:
        server.shutdown()
        server.server_close()


def test_gemini_backend_calls_interactions_api_with_schema(monkeypatch):
    captured = {}

    class _FakeInteractions:
        def create(self, **kwargs):
            captured.update(kwargs)
            payload = {
                "selected_candidate_id": 1,
                "target_name": "water bottle",
                "material": "PET plastic",
                "fragility_score": 2,
                "estimated_stiffness": "rigid",
                "surface_friction": "slippery",
                "estimated_weight_g": 500,
                "contents_uncertain": True,
                "recommended_preset": "heavy",
                "force_multiplier": 1.1,
                "grasp_strategy": "top_down",
                "confidence": 0.91,
                "reasoning": "Smooth PET bottle requires firm hold and test-lift check.",
            }
            return types.SimpleNamespace(output_text=json.dumps(payload))

    class _FakeClient:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.interactions = _FakeInteractions()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_google.genai = fake_genai
    monkeypatch.setitem(__import__("sys").modules, "google", fake_google)
    monkeypatch.setitem(__import__("sys").modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")

    cfg = VLMGraspConfig.from_yaml(backend_override="gemini")
    backend = create_vlm_backend(cfg)
    ok, _ = backend.health_check()
    assert ok is True

    img = np.zeros((160, 200, 3), dtype=np.uint8)
    assessment = backend.analyze_scene(img, "grab the water bottle")
    assert captured["api_key"] == "test-key-123"
    assert captured["model"] == "gemini-4-hydrogen"
    assert captured["response_format"]["mime_type"] == "application/json"
    assert "schema" in captured["response_format"]
    assert captured["input"][1]["type"] == "image"
    assert assessment.recommended_preset == "heavy"
    assert assessment.raw_backend == "gemini"
