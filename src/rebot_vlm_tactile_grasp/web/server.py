"""Flask Web Console server exposing MJPEG RGB/Depth/Tactile streams and multi-turn VLM chat APIs."""

from __future__ import annotations

import atexit
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

from flask import Flask, Response, jsonify, request, send_from_directory

from .. import __version__
from ..config import VLMGraspConfig
from .robot_hub import RobotHub

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _mjpeg_generator(hub: RobotHub, stream_name: str, fps: float = 15.0) -> Iterator[bytes]:
    interval = 1.0 / max(2.0, float(fps))
    while True:
        frame = hub.get_jpeg(stream_name)
        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n" + frame + b"\r\n"
            )
        time.sleep(interval)


def create_app(hub: RobotHub, *, on_shutdown_request: Optional[Callable[[], None]] = None) -> Flask:
    """Create a configured Flask app wired to the given `RobotHub` instance."""
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    app.config["JSON_AS_ASCII"] = False

    @app.route("/")
    def index():
        return send_from_directory(str(STATIC_DIR), "index.html")

    @app.route("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.route("/stream/<name>")
    def stream_feed(name: str):
        if name not in ("rgb", "depth", "tactile", "pointcloud"):
            return jsonify({"error": f"Unknown stream: {name}"}), 404
        return Response(
            _mjpeg_generator(hub, name, fps=8.0 if name == "pointcloud" else hub.vlm_config.web.stream_fps),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.route("/snapshot/<name>.jpg")
    def snapshot_jpeg(name: str):
        if name not in ("rgb", "depth", "tactile", "pointcloud"):
            return jsonify({"error": f"Unknown snapshot: {name}"}), 404
        data = hub.get_jpeg(name)
        if data is None:
            return jsonify({"error": "Stream warming up"}), 503
        return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.route("/api/pointcloud/refresh", methods=["POST"])
    def api_pointcloud_refresh():
        try:
            meta = hub.refresh_pointcloud_preview()
            return jsonify({"ok": True, "pointcloud_meta": meta})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/pointcloud/view", methods=["POST"])
    def api_pointcloud_view():
        body = request.get_json(silent=True) or {}
        try:
            meta = hub.set_pointcloud_view(
                yaw_delta_deg=body.get("yaw_delta_deg"),
                pitch_delta_deg=body.get("pitch_delta_deg"),
                yaw_deg=body.get("yaw_deg"),
                pitch_deg=body.get("pitch_deg"),
                live_anygrasp=body.get("live_anygrasp"),
            )
            return jsonify({"ok": True, "pointcloud_meta": meta})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/state", methods=["GET"])
    def api_state():
        return jsonify(hub.get_public_state())

    @app.route("/api/chat", methods=["POST"])
    def api_chat():
        body = request.get_json(silent=True) or {}
        message = str(body.get("message", "")).strip()
        if not message:
            return jsonify({"error": "请输入指令或对话内容"}), 400
        try:
            res = hub.handle_chat(message)
            return jsonify(res)
        except Exception as exc:
            hub.log("error", f"/api/chat error: {exc}")
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/chat/clear", methods=["POST"])
    def api_chat_clear():
        hub.clear_chat()
        return jsonify({"ok": True})

    @app.route("/api/plan/approve", methods=["POST"])
    def api_plan_approve():
        body = request.get_json(silent=True) or {}
        plan_id = body.get("plan_id")
        try:
            return jsonify(hub.approve_pending_plan(plan_id))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/plan/cancel", methods=["POST"])
    def api_plan_cancel():
        return jsonify(hub.cancel_pending_plan())

    @app.route("/api/robot/action", methods=["POST"])
    def api_robot_action():
        body = request.get_json(silent=True) or {}
        action = str(body.get("action", "")).strip().lower()
        try:
            return jsonify(hub.execute_direct_action(action))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/backend", methods=["POST"])
    def api_backend():
        body = request.get_json(silent=True) or {}
        name = str(body.get("backend", "")).strip().lower()
        if not name:
            return jsonify({"error": "Missing backend name"}), 400
        try:
            return jsonify(hub.switch_backend(name))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/settings", methods=["POST"])
    def api_settings():
        body = request.get_json(silent=True) or {}
        try:
            res = hub.update_settings(
                dry_run=body.get("dry_run"),
                require_confirmation=body.get("require_confirmation"),
                preset=body.get("preset"),
            )
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/memory", methods=["GET"])
    def api_memory_list():
        return jsonify({"entries": hub.get_memory_entries()})

    @app.route("/api/memory/clear", methods=["POST"])
    def api_memory_clear():
        hub.clear_memory()
        return jsonify({"ok": True})

    @app.route("/api/system/shutdown", methods=["POST"])
    def api_system_shutdown():
        hub.log("info", "Web UI requested safe shutdown -> safe-homing robot & stopping server...")

        def _do_shutdown() -> None:
            time.sleep(0.25)
            if on_shutdown_request is not None:
                on_shutdown_request()
            else:
                hub.shutdown()
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=_do_shutdown, name="vlm-web-shutdown", daemon=True).start()
        return jsonify({"ok": True, "message": "正在安全归零并关闭服务…"})

    return app


def run_web_console(
    *,
    config_path: Optional[Path] = None,
    hardware_config_path: Optional[Path] = None,
    backend_override: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    mock_hardware: bool = False,
    estimator: str = "anygrasp",
    dry_run: Optional[bool] = None,
    move_ready_on_start: bool = True,
) -> int:
    """Start `RobotHub` + Flask Web Console with guaranteed safe-home teardown on exit."""
    vlm_cfg = VLMGraspConfig.from_yaml(config_path, backend_override=backend_override)
    bind_host = host or vlm_cfg.web.host
    bind_port = int(port or vlm_cfg.web.port)

    hub = RobotHub(
        vlm_cfg,
        hardware_config_path=hardware_config_path,
        mock_hardware=mock_hardware,
        estimator=estimator,
        dry_run=dry_run,
        move_ready_on_start=move_ready_on_start,
    )

    cleaned_up = {"done": False}

    def _safe_cleanup(*_args) -> None:
        if cleaned_up["done"]:
            return
        cleaned_up["done"] = True
        hub.shutdown()

    atexit.register(_safe_cleanup)

    def _sig_handler(signum, _frame):
        print(f"\n[WebConsole] Signal {signum} received -> safe-homing robot & shutting down...")
        _safe_cleanup()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    hub.start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app = create_app(hub, on_shutdown_request=_safe_cleanup)

    tac_hw = (hub.get_public_state().get("tactile") or {}).get("hardware") or {}
    tac_summary = tac_hw.get("adapter_summary", "USB-TTL")
    print(
        f"\n============================================================\n"
        f"  reBot VLM Tactile Web Console v{__version__}\n"
        f"  URL      : http://{bind_host}:{bind_port}\n"
        f"  Mode     : {'MOCK SIMULATION' if mock_hardware else 'REAL HARDWARE (B601-RS + SEN0705 + RGB-D)'}\n"
        f"  Tactile  : {tac_summary}\n"
        f"  VLM      : {hub.pipeline.backend.name} ({hub.pipeline.backend.model})\n"
        f"  Dry-Run  : {hub.dry_run}  |  Confirm-Before-Motion: {hub.require_confirmation}\n"
        f"============================================================\n",
        flush=True,
    )
    try:
        app.run(host=bind_host, port=bind_port, debug=False, threaded=True, use_reloader=False)
    finally:
        _safe_cleanup()
    return 0
