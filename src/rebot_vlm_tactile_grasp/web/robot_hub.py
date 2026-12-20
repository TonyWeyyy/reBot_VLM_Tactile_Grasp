"""Thread-safe live RobotHub unifying RGB-D camera, YOLO, AnyGrasp/SideCup, B601-RS arm,
dual 4x8 SEN0705 tactile arrays, multi-turn VLM chat, and serialized safe motion execution.

Supports both real hardware (`mock_hardware=False`) and zero-hardware interactive simulation
(`mock_hardware=True`) so the full Web Console can be developed, tested, and demoed anywhere.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from rebot_tactile import DualTactileReading, GraspConfig, GraspPreset

from .. import __version__
from ..config import VLMGraspConfig
from ..pipeline import ChatTurnPlanResult, VLMTactileGraspPipeline
from ..schemas import CandidateObject, ChatMessage
from ..tactile_hardware import summarize_tactile_hardware
from .pointcloud_viz import (
    build_colored_cloud_from_rgbd,
    render_pointcloud_grasp_canvas,
    sample_colors_for_cloud,
)


def _mat4_to_pose6d(T: np.ndarray) -> Dict[str, float]:
    """Convert a 4x4 SE(3) matrix to XYZ (m) + ZYX Euler RPY (rad & deg)."""
    T = np.asarray(T, dtype=np.float64)
    x, y, z = float(T[0, 3]), float(T[1, 3]), float(T[2, 3])
    R = T[:3, :3]
    sy = math.sqrt(max(0.0, float(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])))
    if sy > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = 0.0
    return {
        "x": round(x, 4),
        "y": round(y, 4),
        "z": round(z, 4),
        "roll": round(roll, 4),
        "pitch": round(pitch, 4),
        "yaw": round(yaw, 4),
        "roll_deg": round(math.degrees(roll), 1),
        "pitch_deg": round(math.degrees(pitch), 1),
        "yaw_deg": round(math.degrees(yaw), 1),
    }


def _pose6d_tuple_to_dict(p: Optional[Tuple[float, ...]]) -> Optional[Dict[str, float]]:
    if p is None or len(p) < 6:
        return None
    return {
        "x": round(float(p[0]), 4),
        "y": round(float(p[1]), 4),
        "z": round(float(p[2]), 4),
        "roll": round(float(p[3]), 4),
        "pitch": round(float(p[4]), 4),
        "yaw": round(float(p[5]), 4),
        "roll_deg": round(math.degrees(float(p[3])), 1),
        "pitch_deg": round(math.degrees(float(p[4])), 1),
        "yaw_deg": round(math.degrees(float(p[5])), 1),
    }


def _detections_to_candidates(
    detections: list[Any],
    depth_mm: Optional[np.ndarray],
    K: Optional[np.ndarray],
) -> list[CandidateObject]:
    out: list[CandidateObject] = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
        w_cm = h_cm = None
        center_xyz = None
        if depth_mm is not None and K is not None:
            dh, dw = depth_mm.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(dw, x2), min(dh, y2)
            roi = depth_mm[cy1:cy2, cx1:cx2]
            valid = roi[(roi > 80) & (roi < 1500)]
            if valid.size >= 15:
                z_m = float(np.median(valid)) / 1000.0
                fx, fy = float(K[0, 0]), float(K[1, 1])
                cx_k, cy_k = float(K[0, 2]), float(K[1, 2])
                if fx > 1.0 and fy > 1.0:
                    w_cm = round((max(1, x2 - x1) * z_m / fx) * 100.0, 1)
                    h_cm = round((max(1, y2 - y1) * z_m / fy) * 100.0, 1)
                    u_mid, v_mid = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    center_xyz = (
                        round((u_mid - cx_k) * z_m / fx, 4),
                        round((v_mid - cy_k) * z_m / fy, 4),
                        round(z_m, 4),
                    )
        out.append(
            CandidateObject(
                candidate_id=idx,
                label=str(det.class_name),
                confidence=float(det.conf),
                bbox_xyxy=(x1, y1, x2, y2),
                width_cm=w_cm,
                height_cm=h_cm,
                center_xyz_m=center_xyz,
            )
        )
    return out


def _render_depth_colormap(
    depth_mm: Optional[np.ndarray],
    *,
    min_mm: float = 150.0,
    max_mm: float = 900.0,
    candidates: Optional[List[CandidateObject]] = None,
) -> np.ndarray:
    """Render a clean colorized depth map with metric legend and object distances."""
    if depth_mm is None or depth_mm.size == 0:
        canvas = np.full((360, 640, 3), 24, dtype=np.uint8)
        cv2.putText(canvas, "No Depth Stream", (200, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (140, 150, 170), 2, cv2.LINE_AA)
        return canvas

    depth_f = depth_mm.astype(np.float32)
    valid = (depth_f > 50.0) & (depth_f < 2500.0)
    norm = np.clip((depth_f - min_mm) / max(1.0, max_mm - min_mm), 0.0, 1.0)
    gray = ((1.0 - norm) * 255.0).astype(np.uint8)
    cmap_code = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(gray, cmap_code)
    colored[~valid] = (18, 22, 30)

    # Resize down nicely for smooth streaming
    h, w = colored.shape[:2]
    if w > 640:
        scale = 640.0 / float(w)
        colored = cv2.resize(colored, (640, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0

    ch, cw = colored.shape[:2]
    if candidates:
        for c in candidates:
            if c.bbox_xyxy is None:
                continue
            x1, y1, x2, y2 = [int(round(v * scale)) for v in c.bbox_xyxy]
            cv2.rectangle(colored, (x1, y1), (x2, y2), (245, 245, 245), 1)
            dist_txt = f"#{c.candidate_id}"
            if c.center_xyz_m is not None:
                dist_txt += f" {c.center_xyz_m[2]*100:.0f}cm"
            cv2.putText(
                colored,
                dist_txt,
                (max(4, x1), max(16, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    # Colorbar legend on right margin
    bar_h = min(140, ch - 40)
    bar_w = 12
    x0, y0 = cw - 24, 20
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    bar_img = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cmap_code)
    colored[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar_img
    cv2.rectangle(colored, (x0, y0), (x0 + bar_w, y0 + bar_h), (210, 210, 210), 1)
    cv2.putText(colored, f"{min_mm/10:.0f}cm", (x0 - 44, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(colored, f"{max_mm/10:.0f}cm", (x0 - 44, y0 + bar_h), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)

    center_d = float(np.median(depth_f[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4]))
    cv2.circle(colored, (cw // 2, ch // 2), 4, (255, 255, 255), 1)
    cv2.putText(
        colored,
        f"DEPTH | Center: {center_d:.0f}mm",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return colored


def _render_tactile_canvas(
    left_mat: np.ndarray,
    right_mat: np.ndarray,
    *,
    left_force: float,
    right_force: float,
    total_force: float,
    peak_taxel: float,
    balance: float,
    preset: str,
    slip_flag: bool,
    holding: bool,
    adapter_label: str = "",
    scale: float = 160.0,
) -> np.ndarray:
    """Render a crisp 640x360 dual 4x8 SEN0705 tactile heatmap dashboard canvas (BGR)."""
    canvas = np.full((360, 640, 3), (20, 24, 34), dtype=np.uint8)
    cmap_code = getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_JET)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (640, 42), (28, 34, 48), -1)
    status_color = (70, 230, 120) if holding else (160, 175, 195)
    if slip_flag:
        status_color = (60, 110, 255)
    chip_tag = f" [{adapter_label}]" if adapter_label else ""
    cv2.putText(
        canvas,
        f"SEN0705 4x8{chip_tag}  |  PRESET: {preset.upper()}",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    badge = "SLIP!" if slip_flag else ("HOLDING" if holding else "IDLE")
    cv2.putText(canvas, badge, (540, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2, cv2.LINE_AA)

    def _draw_finger(mat: np.ndarray, title: str, x0: int, y0: int, force_val: float) -> None:
        cell_w, cell_h = 33, 44
        grid_w, grid_h = cell_w * 8, cell_h * 4
        cv2.putText(canvas, f"{title}  (F={force_val:.0f})", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (205, 220, 245), 1, cv2.LINE_AA)
        m = np.asarray(mat, dtype=np.float32)
        if m.shape != (4, 8):
            m = np.zeros((4, 8), dtype=np.float32)
        vmax = max(scale, float(np.max(m)) * 1.1, 120.0)
        for r in range(4):
            for c in range(8):
                val = max(0.0, float(m[r, c]))
                intensity = int(np.clip(val / vmax * 255.0, 0, 255))
                col_bgr = tuple(int(v) for v in cv2.applyColorMap(np.array([[intensity]], dtype=np.uint8), cmap_code)[0, 0])
                px1 = x0 + c * cell_w
                py1 = y0 + r * cell_h
                cv2.rectangle(canvas, (px1 + 1, py1 + 1), (px1 + cell_w - 2, py1 + cell_h - 2), col_bgr, -1)
                cv2.rectangle(canvas, (px1 + 1, py1 + 1), (px1 + cell_w - 2, py1 + cell_h - 2), (45, 55, 72), 1)
                if val >= 8.0:
                    txt_col = (15, 15, 15) if intensity > 165 else (230, 235, 245)
                    cv2.putText(
                        canvas,
                        f"{int(round(val))}",
                        (px1 + 4, py1 + cell_h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        txt_col,
                        1,
                        cv2.LINE_AA,
                    )
        cv2.rectangle(canvas, (x0, y0), (x0 + grid_w, y0 + grid_h), (85, 105, 138), 1)
        # Tip / Base axis hint
        cv2.putText(canvas, "TIP (c0)", (x0, y0 + grid_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 145, 170), 1, cv2.LINE_AA)
        cv2.putText(canvas, "BASE (c7)", (x0 + grid_w - 58, y0 + grid_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 145, 170), 1, cv2.LINE_AA)

        # Draw Center of Pressure crosshair when force present
        if float(m.sum()) > 15.0:
            rows_idx, cols_idx = np.indices((4, 8))
            w_sum = float(m.sum())
            cr = float((rows_idx * m).sum() / w_sum)
            cc = float((cols_idx * m).sum() / w_sum)
            cx = int(round(x0 + (cc + 0.5) * cell_w))
            cy = int(round(y0 + (cr + 0.5) * cell_h))
            cv2.circle(canvas, (cx, cy), 6, (80, 255, 180), 2)

    _draw_finger(left_mat, "LEFT FINGER", 28, 78, left_force)
    _draw_finger(right_mat, "RIGHT FINGER", 344, 78, right_force)

    # Bottom balance & force bar
    cv2.line(canvas, (20, 286), (620, 286), (48, 58, 78), 1)
    cv2.putText(
        canvas,
        f"F_total: {total_force:.0f}   Peak: {peak_taxel:.0f}   Balance: {balance:+.2f}",
        (28, 314),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (220, 232, 248),
        1,
        cv2.LINE_AA,
    )
    # Balance slider bar (-1 right .. 0 center .. +1 left)
    bx1, bx2, by = 360, 610, 308
    bmid = (bx1 + bx2) // 2
    cv2.rectangle(canvas, (bx1, by - 6), (bx2, by + 6), (42, 52, 70), -1)
    cv2.line(canvas, (bmid, by - 10), (bmid, by + 10), (150, 165, 190), 1)
    marker_x = int(round(bmid - np.clip(balance, -1.0, 1.0) * (bx2 - bx1) * 0.48))
    m_col = (70, 230, 130) if abs(balance) < 0.45 else (45, 180, 255)
    cv2.circle(canvas, (marker_x, by), 7, m_col, -1)
    cv2.putText(canvas, "L", (bx1 - 14, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, "R", (bx2 + 6, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "L<->R Contact Symmetry",
        (422, 338),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (135, 150, 175),
        1,
        cv2.LINE_AA,
    )
    return canvas


@dataclass
class PendingActionRecord:
    """Stores a VLM-proposed robot action awaiting operator approval (or currently running)."""

    plan_id: str
    turn_result: ChatTurnPlanResult
    snap_color: np.ndarray
    snap_depth: Optional[np.ndarray]
    snap_dets: list[Any]
    candidates: list[CandidateObject]
    planned_poses: Dict[str, Optional[Dict[str, float]]] = field(default_factory=dict)
    raw_poses: Dict[str, Any] = field(default_factory=dict)
    chosen_planner: str = ""
    status: str = "pending"  # pending | running | completed | failed | cancelled
    error: Optional[str] = None
    created_at: str = ""


class RobotHub:
    """Live hardware/mock coordinator backing the Web Console."""

    def __init__(
        self,
        vlm_config: VLMGraspConfig,
        *,
        hardware_config_path: Optional[Path] = None,
        mock_hardware: bool = False,
        estimator: str = "anygrasp",
        dry_run: Optional[bool] = None,
        require_confirmation: Optional[bool] = None,
        move_ready_on_start: bool = True,
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[3]
        self.vlm_config = vlm_config
        self.pipeline = VLMTactileGraspPipeline(vlm_config)
        self.mock_hardware = bool(mock_hardware)
        self.estimator = str(estimator).strip().lower()
        self.dry_run = bool(vlm_config.web.default_dry_run if dry_run is None else dry_run)
        self.require_confirmation = bool(
            vlm_config.web.require_confirmation if require_confirmation is None else require_confirmation
        )
        self.move_ready_on_start = bool(move_ready_on_start)

        hw_rel = vlm_config.integration.get("hardware_config") or "configs/robot_hardware.yaml"
        self.hw_config_path = Path(hardware_config_path) if hardware_config_path else vlm_config.resolve_path(hw_rel)
        self.hw_cfg: Dict[str, Any] = {}
        if self.hw_config_path.is_file():
            from ..robot_runtime.utils.camera_utils import load_config

            self.hw_cfg = load_config(self.hw_config_path)

        # Thread synchronization
        self._state_lock = threading.Lock()
        self._motion_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None

        # Live hardware handles (None in mock_hardware mode)
        self._cam: Any = None
        self._K: Optional[np.ndarray] = None
        self._T_hand_eye: Optional[np.ndarray] = None
        self._yolo_model: Any = None
        self._yolo_opts: Dict[str, Any] = {}
        self._est_mod: Any = None
        self._est_net: Any = None
        self._robot: Any = None

        # Live shared buffers
        self._started = False
        self._robot_status_str = "initializing"
        self._busy = False
        self._holding = False
        self._held_object: Optional[str] = None
        self._active_preset = "standard"
        self._fps = 0.0

        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._latest_dets: list[Any] = []
        self._latest_candidates: list[CandidateObject] = []

        self._rgb_jpeg: Optional[bytes] = None
        self._depth_jpeg: Optional[bytes] = None
        self._tactile_jpeg: Optional[bytes] = None
        self._pointcloud_jpeg: Optional[bytes] = None
        self._pointcloud_meta: Dict[str, Any] = {
            "planner": "Live AnyGrasp",
            "target": "",
            "points": 0,
            "grippers": 0,
            "updated_at": "",
            "seq": 0,
            "live_anygrasp": True,
            "yaw_deg": -24.0,
            "pitch_deg": 22.0,
        }
        self._last_grasp_pose: Optional[Tuple[float, ...]] = None
        self._est_lock = threading.Lock()
        self._anygrasp_thread: Optional[threading.Thread] = None
        self._live_anygrasp_enabled: bool = True
        self._pc_yaw_deg: float = -24.0
        self._pc_pitch_deg: float = 22.0
        self._live_grasps: Any = None
        self._live_best_grasp: Any = None
        self._live_place_cam: Optional[np.ndarray] = None
        self._live_pc_planner: str = "Live AnyGrasp"
        self._live_pc_target: str = ""
        self._plan_viz_hold_until: float = 0.0
        self._tactile_err_logged: bool = False

        # Mock / live telemetry state
        self._tcp_pose: Dict[str, float] = {
            "x": 0.30,
            "y": 0.0,
            "z": 0.30,
            "roll": 0.0,
            "pitch": 0.70,
            "yaw": 0.0,
            "roll_deg": 0.0,
            "pitch_deg": 40.1,
            "yaw_deg": 0.0,
        }
        self._joints_rad: List[float] = [0.0, 0.35, -0.70, 0.0, 0.35, 0.0]
        self._gripper_state: Dict[str, Any] = {
            "position_mm": 80.0,
            "angle_rad": 5.0,
            "velocity": 0.0,
            "torque_nm": 0.0,
            "holding": False,
            "held_object": None,
        }
        self._tactile_state: Dict[str, Any] = {
            "active": True,
            "preset": "standard",
            "left_force": 0.0,
            "right_force": 0.0,
            "total_force": 0.0,
            "total_force_n": None,
            "peak_taxel": 0.0,
            "balance": 0.0,
            "both_contact": False,
            "any_contact": False,
            "slipping": False,
            "left_matrix": [[0.0] * 8 for _ in range(4)],
            "right_matrix": [[0.0] * 8 for _ in range(4)],
        }
        self._force_history: Deque[Dict[str, float]] = deque(maxlen=120)
        self._tactile_hw_info: Dict[str, Any] = {
            "mock": self.mock_hardware,
            "adapter_summary": "CH343P (Mock)" if self.mock_hardware else "Detecting...",
            "auto_discovered": False,
            "left": {},
            "right": {},
        }
        self._planned_poses: Dict[str, Optional[Dict[str, float]]] = {}
        self._planned_grasp_overlay: Any = None
        self._planned_place_pixel: Optional[Tuple[int, int]] = None

        # Multi-turn conversation & pending action state
        self._chat_history: List[Dict[str, Any]] = []
        self._activity_log: Deque[Dict[str, str]] = deque(maxlen=120)
        self._pending: Optional[PendingActionRecord] = None
        self._vlm_online: bool = False
        self._vlm_detail: str = "checking..."
        self._last_vlm_check_t: float = 0.0
        self._mock_tick = 0
        self._mock_cup_pos = (240, 210)
        self._mock_block_pos = (425, 235)
        self._mock_tray_pos = (510, 175)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def log(self, level: str, message: str) -> None:
        entry = {"ts": time.strftime("%H:%M:%S"), "level": level, "msg": str(message)}
        with self._state_lock:
            self._activity_log.append(entry)
        print(f"[{entry['ts']}][{level.upper()}] {message}", flush=True)

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()

        if self.mock_hardware:
            self._K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 180.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            self._tactile_hw_info = summarize_tactile_hardware({"mock": True}, probe=False)
            self._robot_status_str = "ready (mock)"
            self.log("info", f"Web Console started in MOCK hardware mode (VLM={self.pipeline.backend.name}:{self.pipeline.backend.model})")
        else:
            self._init_real_hardware()

        self._refresh_vlm_health(force=True)
        self._started = True
        self._capture_thread = threading.Thread(
            target=self._background_loop,
            name="vlm-web-capture-loop",
            daemon=True,
        )
        self._capture_thread.start()
        self._anygrasp_thread = threading.Thread(
            target=self._live_anygrasp_loop,
            name="vlm-web-live-anygrasp",
            daemon=True,
        )
        self._anygrasp_thread.start()

    def _init_real_hardware(self) -> None:
        from ..robot_runtime.core.robot_session import RobotSession
        from ..robot_runtime.drivers.camera import make_camera
        from ..robot_runtime.utils.camera_utils import load_hand_eye
        from ..robot_runtime.utils.yolo_utils import load_yolo

        cfg = self.hw_cfg
        cam_cfg = cfg.get("camera", {})
        self.log("info", f"Initializing camera: {cam_cfg.get('type', 'orbbec_gemini2')} ...")
        self._cam = make_camera(cfg)
        self._cam.open()
        self._cam.warm_up(8)
        self._K = self._cam.K.astype(np.float64)

        cam_type = str(cam_cfg.get("type", "")).lower()
        calib_dir = (cfg.get("calibration") or {}).get("calibration_dir")
        T_he, he_mode = load_hand_eye(self.project_root, cam_type, calibration_dir=calib_dir)
        if T_he is not None and he_mode == "eye_in_hand":
            self._T_hand_eye = T_he
            self.log("info", f"Loaded eye-in-hand calibration for {cam_type}.")
        else:
            self._T_hand_eye = None
            self.log("warn", "Hand-eye calibration not found; grasp execution disabled.")

        self.log("info", "Loading YOLOE open-vocabulary detector (referencing external weights)...")
        self._yolo_model, self._yolo_opts = load_yolo(cfg, project_root=self.project_root)

        self.log("info", f"Loading 6-DoF grasp estimator: {self.estimator} (referencing external SDK)...")
        if self.estimator == "anygrasp":
            from ..robot_runtime.utils import anygrasp_utils as est_mod

            self._est_mod = est_mod
            self._est_net = est_mod.build_detector(cfg.get("anygrasp", {}), None)
        else:
            from ..robot_runtime.utils import graspnet_utils as est_mod

            self._est_mod = est_mod
            ckpt = cfg.get("graspnet", {}).get("checkpoint", "../rebot_grasp/sdk/graspnet-baseline/checkpoints/checkpoint-rs.tar")
            self._est_net = est_mod.build_net(ckpt, 300)

        self.log("info", "Connecting to reBot Arm B601-RS + dual SEN0705 tactile sensors...")
        self._robot = RobotSession(
            cfg,
            dry_run=not self.move_ready_on_start,
            move_ready_in_dry_run=False,
            init_ik=True,
        )
        self._robot.start()
        self._robot.dry_run = False
        hw_info = getattr(self._robot.grasp_driver, "tactile_hardware_info", None)
        if not isinstance(hw_info, dict):
            hw_info = summarize_tactile_hardware(cfg.get("tactile"), probe=False)
        self._tactile_hw_info = dict(hw_info)
        l_dev = (hw_info.get("left") or {}).get("resolved_device") or (hw_info.get("left") or {}).get("configured_port")
        r_dev = (hw_info.get("right") or {}).get("resolved_device") or (hw_info.get("right") or {}).get("configured_port")
        self.log(
            "info",
            f"Tactile hardware: {hw_info.get('adapter_summary', 'USB-TTL')} (L={l_dev}, R={r_dev})",
        )
        self._robot_status_str = "ready"
        self.log("info", "Real hardware initialized and parked at Ready Pose.")

    def shutdown(self) -> None:
        if not self._started:
            return
        self._stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None
        if self._anygrasp_thread is not None:
            self._anygrasp_thread.join(timeout=2.0)
            self._anygrasp_thread = None

        if self._robot is not None:
            self.log("info", "Safe-homing B601-RS arm and closing tactile reader...")
            try:
                self._robot.close()
            except Exception as exc:
                self.log("error", f"Robot close error: {exc}")
            self._robot = None
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        self._started = False

    # ------------------------------------------------------------------
    # Background live stream & telemetry loop (never stalls motor heartbeat)
    # ------------------------------------------------------------------
    def _refresh_vlm_health(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_vlm_check_t) < 6.0:
            return
        self._last_vlm_check_t = now
        try:
            ok, detail = self.pipeline.backend.health_check()
        except Exception as exc:
            ok, detail = False, str(exc)
        with self._state_lock:
            self._vlm_online = bool(ok)
            self._vlm_detail = str(detail)

    def _background_loop(self) -> None:
        target_dt = 1.0 / max(4.0, float(self.vlm_config.web.stream_fps))
        jpeg_q = int(self.vlm_config.web.jpeg_quality)
        frame_idx = 0
        last_t = time.monotonic()

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            frame_idx += 1
            if frame_idx % 90 == 0:
                threading.Thread(target=self._refresh_vlm_health, daemon=True).start()
            try:
                if self.mock_hardware:
                    rgb, depth, dets = self._generate_mock_frame()
                else:
                    rgb, depth = self._cam.get_frame()
                    if rgb is None or depth is None:
                        time.sleep(0.02)
                        continue
                    dets = self._latest_dets
                    if self._yolo_model is not None and (
                        frame_idx == 1 or frame_idx % int(self._yolo_opts.get("infer_every", 4)) == 0
                    ):
                        from ..robot_runtime.utils.yolo_utils import detect_objects

                        _, dets = detect_objects(self._yolo_model, rgb, self._yolo_opts)

                candidates = _detections_to_candidates(dets, depth, self._K)
                self._refresh_robot_and_tactile_telemetry()

                # Render annotated RGB frame
                rgb_vis = self._render_rgb_overlay(rgb, dets, candidates)
                depth_vis = _render_depth_colormap(depth, candidates=candidates)

                with self._state_lock:
                    tac = dict(self._tactile_state)
                    holding = self._holding
                    hw_summary = str(self._tactile_hw_info.get("adapter_summary") or "")
                chip_short = hw_summary.split(" (")[0] if " (" in hw_summary and not hw_summary.endswith("(Mock)") else hw_summary
                tactile_vis = _render_tactile_canvas(
                    np.asarray(tac["left_matrix"], dtype=np.float32),
                    np.asarray(tac["right_matrix"], dtype=np.float32),
                    left_force=float(tac["left_force"]),
                    right_force=float(tac["right_force"]),
                    total_force=float(tac["total_force"]),
                    peak_taxel=float(tac["peak_taxel"]),
                    balance=float(tac["balance"]),
                    preset=str(tac["preset"]),
                    slip_flag=bool(tac["slipping"]),
                    holding=holding,
                    adapter_label=chip_short,
                )

                ok1, b_rgb = cv2.imencode(".jpg", rgb_vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                ok2, b_dep = cv2.imencode(".jpg", depth_vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                ok3, b_tac = cv2.imencode(".jpg", tactile_vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])

                now = time.monotonic()
                dt_loop = max(1e-3, now - last_t)
                last_t = now
                fps_inst = 1.0 / dt_loop

                with self._state_lock:
                    self._latest_rgb = rgb
                    self._latest_depth = depth
                    self._latest_dets = dets
                    self._latest_candidates = candidates
                    if ok1:
                        self._rgb_jpeg = b_rgb.tobytes()
                    if ok2:
                        self._depth_jpeg = b_dep.tobytes()
                    if ok3:
                        self._tactile_jpeg = b_tac.tobytes()
                    self._fps = 0.85 * self._fps + 0.15 * fps_inst if self._fps > 0 else fps_inst

                # Continuously stream live 3D RGB-D point cloud + cached AnyGrasp candidate grippers (~7-8 Hz)
                if depth is not None and self._K is not None and (frame_idx == 1 or frame_idx % 2 == 0):
                    with self._state_lock:
                        cur_grasps = self._live_grasps
                        cur_best = self._live_best_grasp
                        cur_place = self._live_place_cam
                        cur_planner = self._live_pc_planner
                        cur_target = self._live_pc_target
                    self._update_pointcloud_from_rgbd(
                        rgb,
                        depth,
                        best_grasp=cur_best,
                        candidate_grasps=cur_grasps,
                        place_center_cam=cur_place,
                        planner_name=cur_planner,
                        target_name=cur_target,
                    )
            except Exception as exc:
                self.log("warn", f"Capture loop warning: {exc}")
                time.sleep(0.1)

            elapsed = time.monotonic() - t0
            if elapsed < target_dt:
                self._stop_event.wait(target_dt - elapsed)

    def _live_anygrasp_loop(self) -> None:
        """Continuously infer Top-20 AnyGrasp candidate gripper poses in background for live 3D display."""
        from types import SimpleNamespace

        while not self._stop_event.is_set():
            self._stop_event.wait(0.85)
            if self._stop_event.is_set():
                break

            with self._state_lock:
                enabled = self._live_anygrasp_enabled
                busy = self._busy
                hold_until = self._plan_viz_hold_until
                rgb = self._latest_rgb.copy() if self._latest_rgb is not None else None
                depth = self._latest_depth.copy() if self._latest_depth is not None else None
                K = self._K.copy() if self._K is not None else None
                held = self._held_object

            if not enabled or busy or time.monotonic() < hold_until or rgb is None or depth is None or K is None:
                continue

            if self.mock_hardware:
                # Synthesize realistic live Top-12 candidate grippers hovering over mock objects
                t_phase = time.monotonic() * 0.6
                mock_cands = []
                targets = []
                if held != "paper coffee cup":
                    targets.append((np.array([-0.055, 0.020, 0.435]), 0.068))
                if held != "red block":
                    targets.append((np.array([0.095, 0.045, 0.510]), 0.050))
                for t_idx, (base_xyz, gw) in enumerate(targets):
                    for k in range(6):
                        ang = (k - 2.5) * 0.28 + 0.08 * math.sin(t_phase + k)
                        ca, sa = math.cos(ang), math.sin(ang)
                        R = np.array([[0.0, -sa, ca], [0.0, ca, sa], [1.0, 0.0, 0.0]], dtype=np.float64)
                        offset = np.array([(k - 2.5) * 0.008, (t_idx - 0.5) * 0.004, (k % 3) * 0.005])
                        mock_cands.append(
                            SimpleNamespace(
                                translation=base_xyz + offset,
                                rotation_matrix=R,
                                width=gw,
                                depth=0.025,
                                score=max(0.25, 0.94 - 0.07 * k - 0.05 * t_idx),
                            )
                        )
                mock_cands.sort(key=lambda g: g.score, reverse=True)
                with self._state_lock:
                    self._live_grasps = mock_cands
                    self._live_best_grasp = mock_cands[0] if mock_cands else None
                    self._live_pc_planner = "Live AnyGrasp (Mock)"
                    self._live_pc_target = ""
                continue

            if self._est_mod is None or self._est_net is None or self.estimator != "anygrasp":
                continue

            if not self._est_lock.acquire(blocking=False):
                continue
            try:
                from ..robot_runtime.drivers.robot.grasp_driver import GRIPPER_MAX_DISTANCE_M
                from ..robot_runtime.utils.camera_utils import compose_cam_to_base_transform

                ag_cfg = self.hw_cfg.get("anygrasp", {})
                preferred_approach = None
                if self._robot is not None and self._T_hand_eye is not None:
                    try:
                        T_c2b = compose_cam_to_base_transform(self._robot.get_tcp_pose(), self._T_hand_eye, self.hw_cfg)
                        preferred_approach = T_c2b[:3, :3].T @ np.array([0.0, 0.0, -1.0])
                    except Exception:
                        preferred_approach = None

                est_res = self._est_mod.infer_frame(
                    self._est_net,
                    rgb,
                    depth,
                    K,
                    cfg=ag_cfg,
                    min_depth=float(ag_cfg.get("min_depth", 0.05)),
                    max_depth=float(ag_cfg.get("max_depth", 1.0)),
                    yolo_model=None,
                    yolo_opts=None,
                    target_class=None,
                    max_grasp_width_m=GRIPPER_MAX_DISTANCE_M,
                    preferred_approach_cam=preferred_approach,
                    build_o3d=False,
                )
                grasps_vis = getattr(est_res, "grasps", None)
                best_vis = getattr(est_res, "best", None)
                if grasps_vis is not None and len(grasps_vis) > 0:
                    try:
                        sorted_g = grasps_vis.sort_by_score()
                        if sorted_g is not None:
                            grasps_vis = sorted_g
                    except Exception:
                        pass
                with self._state_lock:
                    if time.monotonic() >= self._plan_viz_hold_until:
                        self._live_grasps = grasps_vis
                        self._live_best_grasp = best_vis
                        self._live_place_cam = None
                        self._live_pc_planner = "Live AnyGrasp"
                        self._live_pc_target = ""
            except Exception:
                pass
            finally:
                self._est_lock.release()

    def _render_rgb_overlay(
        self,
        rgb_bgr: np.ndarray,
        dets: list[Any],
        candidates: list[CandidateObject],
    ) -> np.ndarray:
        vis = rgb_bgr.copy()
        h, w = vis.shape[:2]
        palette = [(60, 230, 110), (255, 175, 50), (80, 145, 255), (220, 95, 230), (65, 225, 225)]

        # Draw Set-of-Mark candidate boxes matching VLM IDs
        for idx, c in enumerate(candidates):
            if c.bbox_xyxy is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in c.bbox_xyxy]
            color = palette[idx % len(palette)]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            tag = f"#{c.candidate_id} {c.label} {c.confidence:.0%}"
            if c.width_cm is not None and c.height_cm is not None:
                tag += f" ({c.width_cm:.0f}x{c.height_cm:.0f}cm)"
            (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty1 = max(0, y1 - th - bl - 6)
            cv2.rectangle(vis, (x1, ty1), (min(w - 1, x1 + tw + 8), ty1 + th + bl + 6), color, -1)
            cv2.putText(vis, tag, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 18, 24), 1, cv2.LINE_AA)

        # Draw planned grasp projection if active
        with self._state_lock:
            grasp_obj = self._planned_grasp_overlay
            place_px = self._planned_place_pixel
        if grasp_obj is not None and self._K is not None:
            try:
                from ..robot_runtime.utils.visualization import draw_best_grasp_projection

                draw_best_grasp_projection(vis, grasp_obj, self._K)
            except Exception:
                pass
        if place_px is not None:
            cv2.drawMarker(vis, place_px, (40, 230, 255), cv2.MARKER_TILTED_CROSS, 22, 2)
            cv2.putText(vis, "PLACE", (place_px[0] + 10, place_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 230, 255), 2, cv2.LINE_AA)

        # Resize to crisp 640px width for fast low-latency MJPEG streaming
        if w > 640:
            scale = 640.0 / float(w)
            vis = cv2.resize(vis, (640, int(round(h * scale))), interpolation=cv2.INTER_AREA)

        cv2.putText(
            vis,
            f"RGB LIVE {self._fps:.1f}fps | VLM: {self.pipeline.backend.name}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 250, 255),
            1,
            cv2.LINE_AA,
        )
        return vis

    def _refresh_robot_and_tactile_telemetry(self) -> None:
        if self.mock_hardware:
            self._mock_tick += 1
            with self._state_lock:
                holding = self._holding
                preset = self._active_preset
            l_mat = np.zeros((4, 8), dtype=np.float32)
            r_mat = np.zeros((4, 8), dtype=np.float32)
            if holding:
                base_f = {"auto": 1800.0, "ultra_fragile": 310.0, "fragile": 500.0, "soft": 1500.0, "standard": 4600.0, "heavy": 6800.0, "firm": 9900.0}.get(preset, 1500.0)
                jitter = 1.0 + 0.03 * math.sin(self._mock_tick * 0.25)
                peak = (base_f * 0.5 * jitter) / 4.2
                for dr in (1, 2):
                    for dc in (1, 2, 3):
                        w = 1.0 if dc == 2 else 0.55
                        l_mat[dr, dc] = peak * w
                        r_mat[dr, dc] = peak * w * 0.96
            lf = float(l_mat.sum())
            rf = float(r_mat.sum())
            tf = lf + rf
            pk = float(max(l_mat.max(), r_mat.max()))
            bal = (lf - rf) / tf if tf > 1e-3 else 0.0
            with self._state_lock:
                self._tactile_state = {
                    "active": True,
                    "preset": preset,
                    "left_force": round(lf, 1),
                    "right_force": round(rf, 1),
                    "total_force": round(tf, 1),
                    "total_force_n": round(tf * 0.0022, 2) if tf > 0 else 0.0,
                    "peak_taxel": round(pk, 1),
                    "balance": round(bal, 3),
                    "both_contact": lf > 25.0 and rf > 25.0,
                    "any_contact": tf > 25.0,
                    "slipping": False,
                    "left_matrix": np.round(l_mat, 1).tolist(),
                    "right_matrix": np.round(r_mat, 1).tolist(),
                }
                self._force_history.append({"t": round(time.time(), 2), "f": round(tf, 1), "pk": round(pk, 1)})
                self._gripper_state["holding"] = holding
                self._gripper_state["held_object"] = self._held_object
            return

        # Real hardware telemetry (non-blocking cached reads!)
        if self._robot is None:
            return
        try:
            T_tcp = self._robot.get_tcp_pose()
            tcp_dict = _mat4_to_pose6d(T_tcp)
        except Exception:
            tcp_dict = self._tcp_pose

        joints_rad = list(self._joints_rad)
        try:
            if self._robot.arm is not None:
                q_all = self._robot.arm.get_state(request_feedback=False)[0]
                n = int(self._robot.n_joints or 6)
                joints_rad = [round(float(v), 4) for v in q_all[:n]]
        except Exception:
            pass

        g_pos_rad, g_vel, g_tq = 0.0, 0.0, 0.0
        g_pos_mm = 0.0
        is_hold = False
        try:
            g_pos_rad, g_vel, g_tq = self._robot.grasp_driver.get_gripper_state()
            adapter = getattr(self._robot.grasp_driver, "_adapter", None)
            if adapter is not None:
                g_pos_mm = float(adapter.get_state().position_mm)
            else:
                g_pos_mm = max(0.0, min(90.0, float(g_pos_rad) / 5.0 * 90.0))
            is_hold = bool(self._robot.grasp_driver.is_holding())
        except Exception:
            pass

        tac_dict = dict(self._tactile_state)
        try:
            rd: Optional[DualTactileReading] = getattr(self._robot.grasp_driver, "latest_tactile_reading", None)
            gcfg = getattr(self._robot.grasp_driver, "grasp_config", None)
            preset_name = getattr(gcfg, "preset_name", self._active_preset) or self._active_preset
            ctrl = getattr(self._robot.grasp_driver, "_controller", None)
            slip_now = bool(getattr(ctrl, "last_slip_recovered", False)) if ctrl is not None else False
            if rd is not None:
                l_mat = rd.left.corrected if rd.left is not None else np.zeros((4, 8), dtype=np.float32)
                r_mat = rd.right.corrected if rd.right is not None else np.zeros((4, 8), dtype=np.float32)
                left_f = float(rd.left_features.total_force) if rd.left_features is not None else float(l_mat.sum())
                right_f = float(rd.right_features.total_force) if rd.right_features is not None else float(r_mat.sum())
                tac_dict = {
                    "active": True,
                    "preset": str(preset_name),
                    "left_force": round(left_f, 1),
                    "right_force": round(right_f, 1),
                    "total_force": round(float(rd.total_force), 1),
                    "total_force_n": round(float(rd.total_force_n), 2) if rd.total_force_n is not None else None,
                    "peak_taxel": round(float(rd.peak_taxel), 1),
                    "balance": round(float(rd.contact_balance), 3),
                    "both_contact": bool(rd.both_contact),
                    "any_contact": bool(rd.any_contact),
                    "slipping": slip_now,
                    "left_matrix": np.round(l_mat, 1).tolist(),
                    "right_matrix": np.round(r_mat, 1).tolist(),
                }
        except Exception as exc:
            if not self._tactile_err_logged:
                self._tactile_err_logged = True
                self.log("warn", f"Tactile telemetry read error: {exc}")

        with self._state_lock:
            self._tcp_pose = tcp_dict
            self._joints_rad = joints_rad
            self._holding = is_hold
            if not is_hold:
                self._held_object = None
            self._active_preset = str(tac_dict.get("preset", self._active_preset))
            self._gripper_state = {
                "position_mm": round(g_pos_mm, 1),
                "angle_rad": round(float(g_pos_rad), 3),
                "velocity": round(float(g_vel), 3),
                "torque_nm": round(float(g_tq), 3),
                "holding": is_hold,
                "held_object": self._held_object,
            }
            self._tactile_state = tac_dict
            self._force_history.append(
                {"t": round(time.time(), 2), "f": float(tac_dict["total_force"]), "pk": float(tac_dict["peak_taxel"])}
            )

    def _generate_mock_frame(self) -> Tuple[np.ndarray, np.ndarray, list[Any]]:
        """Synthesize a clean tabletop RGB-D scene with 3 interactive objects for mock testing."""
        from ..robot_runtime.utils.yolo_utils import YoloDetection

        h, w = 360, 640
        rgb = np.full((h, w, 3), (44, 48, 56), dtype=np.uint8)
        # Subtle tabletop perspective grid
        cv2.rectangle(rgb, (40, 70), (600, 330), (68, 72, 82), -1)
        for gx in range(80, 600, 60):
            cv2.line(rgb, (gx, 70), (gx, 330), (78, 82, 92), 1)
        for gy in range(110, 330, 55):
            cv2.line(rgb, (40, gy), (600, gy), (78, 82, 92), 1)

        depth = np.full((h, w), 580, dtype=np.uint16)
        dets: list[Any] = []

        # 1) Paper coffee cup (unless currently held)
        if self._held_object != "paper coffee cup":
            cx, cy = self._mock_cup_pos
            cv2.ellipse(rgb, (cx, cy + 42), (34, 12), 0, 0, 360, (195, 200, 205), -1)
            pts = np.array([[cx - 42, cy - 42], [cx + 42, cy - 42], [cx + 34, cy + 42], [cx - 34, cy + 42]], np.int32)
            cv2.fillPoly(rgb, [pts], (232, 222, 198))
            cv2.ellipse(rgb, (cx, cy - 42), (42, 13), 0, 0, 360, (245, 240, 228), -1)
            cv2.ellipse(rgb, (cx, cy - 42), (37, 10), 0, 0, 360, (110, 88, 72), -1)
            m0 = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(m0, (cx - 45, cy - 56), (cx + 45, cy + 54), 1, -1)
            depth[m0 > 0] = 435
            dets.append(YoloDetection(0, 0, "paper coffee cup", 0.94, (cx - 45, cy - 56, cx + 45, cy + 54), m0))

        # 2) Red wooden block
        if self._held_object != "red block":
            bx, by = self._mock_block_pos
            cv2.rectangle(rgb, (bx - 28, by - 26), (bx + 28, by + 26), (55, 65, 220), -1)
            cv2.rectangle(rgb, (bx - 28, by - 26), (bx + 28, by + 26), (95, 110, 250), 2)
            m1 = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(m1, (bx - 28, by - 26), (bx + 28, by + 26), 1, -1)
            depth[m1 > 0] = 510
            dets.append(YoloDetection(0, len(dets), "red block", 0.92, (bx - 28, by - 26, bx + 28, by + 26), m1))

        # 3) Silver plate / tray (place destination)
        tx, ty = self._mock_tray_pos
        cv2.ellipse(rgb, (tx, ty), (62, 42), 0, 0, 360, (175, 182, 192), -1)
        cv2.ellipse(rgb, (tx, ty), (48, 32), 0, 0, 360, (145, 152, 162), 2)
        m2 = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(m2, (tx, ty), (62, 42), 0, 0, 360, 1, -1)
        depth[m2 > 0] = 560
        dets.append(YoloDetection(0, len(dets), "silver plate", 0.96, (tx - 62, ty - 42, tx + 62, ty + 42), m2))

        return rgb, depth, dets

    # ------------------------------------------------------------------
    # Stream & state getters
    # ------------------------------------------------------------------
    def get_jpeg(self, stream_name: str) -> Optional[bytes]:
        with self._state_lock:
            if stream_name == "rgb":
                return self._rgb_jpeg
            if stream_name == "depth":
                return self._depth_jpeg
            if stream_name == "tactile":
                return self._tactile_jpeg
            if stream_name == "pointcloud":
                return self._pointcloud_jpeg
        return None

    def _encode_and_store_pointcloud(
        self,
        points_cam: np.ndarray,
        colors_bgr: Optional[np.ndarray],
        *,
        best_grasp: Any = None,
        candidate_grasps: Any = None,
        place_center_cam: Optional[np.ndarray] = None,
        planner_name: str = "AnyGrasp",
        target_name: str = "",
    ) -> None:
        with self._state_lock:
            yaw_deg = self._pc_yaw_deg
            pitch_deg = self._pc_pitch_deg
            live_ag = self._live_anygrasp_enabled
        canvas = render_pointcloud_grasp_canvas(
            points_cam,
            colors_bgr,
            best_grasp=best_grasp,
            candidate_grasps=candidate_grasps,
            place_center_cam=place_center_cam,
            planner_name=planner_name,
            target_name=target_name,
            view_yaw_deg=yaw_deg,
            view_pitch_deg=pitch_deg,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok:
            n_g = 0
            try:
                n_g = len(candidate_grasps) if candidate_grasps is not None else (1 if best_grasp is not None else 0)
            except Exception:
                n_g = 1 if best_grasp is not None else 0
            with self._state_lock:
                self._pointcloud_jpeg = buf.tobytes()
                self._pointcloud_meta = {
                    "planner": planner_name,
                    "target": target_name,
                    "points": int(len(points_cam)) if points_cam is not None else 0,
                    "grippers": int(n_g),
                    "updated_at": time.strftime("%H:%M:%S"),
                    "seq": int(self._pointcloud_meta.get("seq", 0)) + 1,
                    "live_anygrasp": live_ag,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                }

    def set_pointcloud_view(
        self,
        *,
        yaw_delta_deg: Optional[float] = None,
        pitch_delta_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        pitch_deg: Optional[float] = None,
        live_anygrasp: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            if yaw_deg is not None:
                self._pc_yaw_deg = float(yaw_deg)
            elif yaw_delta_deg is not None:
                self._pc_yaw_deg = ((self._pc_yaw_deg + float(yaw_delta_deg) + 180.0) % 360.0) - 180.0
            if pitch_deg is not None:
                self._pc_pitch_deg = max(-85.0, min(85.0, float(pitch_deg)))
            elif pitch_delta_deg is not None:
                self._pc_pitch_deg = max(-85.0, min(85.0, self._pc_pitch_deg + float(pitch_delta_deg)))
            if live_anygrasp is not None:
                self._live_anygrasp_enabled = bool(live_anygrasp)
                if not self._live_anygrasp_enabled:
                    self._live_grasps = None
                    self._live_best_grasp = None
        return self.refresh_pointcloud_preview()

    def _update_pointcloud_from_rgbd(
        self,
        rgb: Optional[np.ndarray],
        depth: Optional[np.ndarray],
        *,
        best_grasp: Any = None,
        candidate_grasps: Any = None,
        place_center_cam: Optional[np.ndarray] = None,
        planner_name: str = "RGB-D Live",
        target_name: str = "",
    ) -> None:
        pts, cols = build_colored_cloud_from_rgbd(rgb, depth, self._K, stride=4)
        self._encode_and_store_pointcloud(
            pts,
            cols,
            best_grasp=best_grasp,
            candidate_grasps=candidate_grasps,
            place_center_cam=place_center_cam,
            planner_name=planner_name,
            target_name=target_name,
        )

    def refresh_pointcloud_preview(self) -> Dict[str, Any]:
        with self._state_lock:
            rgb = self._latest_rgb.copy() if self._latest_rgb is not None else None
            depth = self._latest_depth.copy() if self._latest_depth is not None else None
            cur_grasps = self._live_grasps
            cur_best = self._live_best_grasp
            cur_place = self._live_place_cam
            cur_planner = self._live_pc_planner
            cur_target = self._live_pc_target
        self._update_pointcloud_from_rgbd(
            rgb,
            depth,
            best_grasp=cur_best,
            candidate_grasps=cur_grasps,
            place_center_cam=cur_place,
            planner_name=cur_planner,
            target_name=cur_target,
        )
        with self._state_lock:
            return dict(self._pointcloud_meta)

    def get_public_state(self) -> Dict[str, Any]:
        with self._state_lock:
            pending_dict = None
            if self._pending is not None:
                p = self._pending
                tr = p.turn_result
                gp = tr.grasp_plan
                pending_dict = {
                    "plan_id": p.plan_id,
                    "action": tr.action_plan.action,
                    "reply": tr.action_plan.reply,
                    "status": p.status,
                    "error": p.error,
                    "chosen_planner": p.chosen_planner,
                    "target_name": gp.assessment.target_name if gp else None,
                    "material": gp.assessment.material if gp else None,
                    "fragility_score": gp.assessment.fragility_score if gp else None,
                    "preset": gp.policy_plan.preset_name if gp else None,
                    "strategy": gp.policy_plan.grasp_strategy if gp else None,
                    "target_force": gp.policy_plan.target_force if gp else None,
                    "max_peak_taxel": gp.policy_plan.max_peak_taxel if gp else None,
                    "test_lift": gp.policy_plan.enable_test_lift if gp else None,
                    "memory_applied": gp.policy_plan.memory_applied if gp else None,
                    "stepless_auto": gp.policy_plan.stepless_auto if gp else False,
                    "grasp_prior": gp.policy_plan.grasp_prior_summary if gp else None,
                    "place_target": (
                        tr.place_candidate.label
                        if tr.place_candidate is not None
                        else tr.action_plan.place_target_name
                    ),
                    "place_offset_xyz_m": list(tr.action_plan.place_offset_xyz_m)
                    if tr.action_plan.place_offset_xyz_m
                    else None,
                    "planned_poses": dict(p.planned_poses),
                    "created_at": p.created_at,
                }

            return {
                "version": __version__,
                "mock_hardware": self.mock_hardware,
                "status": self._robot_status_str,
                "busy": self._busy,
                "dry_run": self.dry_run,
                "require_confirmation": self.require_confirmation,
                "fps": round(self._fps, 1),
                "backend": {
                    "active": self.pipeline.backend.name,
                    "model": self.pipeline.backend.model,
                    "available": sorted(self.vlm_config.backends.keys()),
                    "online": self._vlm_online,
                    "detail": self._vlm_detail,
                },
                "tcp_pose": dict(self._tcp_pose),
                "joints_rad": list(self._joints_rad),
                "joints_deg": [round(math.degrees(q), 1) for q in self._joints_rad],
                "gripper": dict(self._gripper_state),
                "tactile": {
                    **{k: v for k, v in self._tactile_state.items() if k not in ("left_matrix", "right_matrix")},
                    "stepless_auto": bool(self.pipeline.mapper.cfg.stepless_auto_mode or self._active_preset == "auto"),
                    "probe": self._extract_probe_telemetry(),
                    "payload_estimate": self._extract_payload_telemetry(),
                    "hardware": dict(self._tactile_hw_info),
                },
                "force_history": list(self._force_history)[-60:],
                "detections": [
                    {
                        "id": c.candidate_id,
                        "label": c.label,
                        "conf": round(c.confidence, 2),
                        "width_cm": c.width_cm,
                        "height_cm": c.height_cm,
                        "center_xyz_m": list(c.center_xyz_m) if c.center_xyz_m else None,
                    }
                    for c in self._latest_candidates
                ],
                "planned_poses": dict(self._planned_poses),
                "pointcloud_meta": dict(self._pointcloud_meta),
                "pending_plan": pending_dict,
                "chat_history": list(self._chat_history)[-40:],
                "memory_count": len(self.pipeline.memory),
                "activity_log": list(self._activity_log)[-30:],
            }

    # ------------------------------------------------------------------
    # Multi-turn VLM Chat + Pose Pre-Planning
    # ------------------------------------------------------------------
    def handle_chat(self, user_message: str) -> Dict[str, Any]:
        msg = (user_message or "").strip()
        if not msg:
            raise ValueError("Message cannot be empty.")

        with self._state_lock:
            snap_color = self._latest_rgb.copy() if self._latest_rgb is not None else np.full((360, 640, 3), 40, dtype=np.uint8)
            snap_depth = self._latest_depth.copy() if self._latest_depth is not None else None
            snap_dets = list(self._latest_dets)
            candidates = list(self._latest_candidates)
            history_objs = [
                ChatMessage(role=m["role"], content=m["content"], timestamp=m.get("ts", ""))
                for m in self._chat_history[-12:]
                if m.get("role") in ("user", "assistant")
            ]
            robot_status = {
                "status": self._robot_status_str,
                "holding": self._holding,
                "held_object": self._held_object,
                "gripper_mm": self._gripper_state.get("position_mm", 0.0),
                "tcp_pose": dict(self._tcp_pose),
                "tactile": {
                    "total_force": self._tactile_state.get("total_force", 0.0),
                    "preset": self._active_preset,
                },
            }
            user_entry = {"role": "user", "content": msg, "ts": time.strftime("%H:%M:%S")}
            self._chat_history.append(user_entry)

        self.log("info", f"[Chat] User: {msg}")
        turn_res = self.pipeline.plan_chat_turn(
            snap_color,
            msg,
            history=history_objs,
            candidates=candidates,
            robot_status=robot_status,
            is_bgr=True,
        )
        ap = turn_res.action_plan
        self.log(
            "info",
            f"[VLM] ({ap.latency_s:.2f}s) action={ap.action} | reply={ap.reply[:80]}",
        )

        # Pre-plan 6-DoF poses (so the operator sees exact planned poses BEFORE approving!)
        planned_poses: Dict[str, Optional[Dict[str, float]]] = {}
        raw_poses: Dict[str, Any] = {}
        chosen_planner = ""
        plan_err: Optional[str] = None
        if ap.action in ("grasp", "pick_and_place", "place"):
            try:
                planned_poses, raw_poses, chosen_planner = self._compute_action_poses(
                    turn_res, snap_color, snap_depth, snap_dets
                )
            except Exception as exc:
                plan_err = str(exc)
                self.log("warn", f"Pose pre-planning failed: {exc}")

        plan_id: Optional[str] = None
        if ap.action != "chat":
            plan_id = uuid.uuid4().hex[:8]
            rec = PendingActionRecord(
                plan_id=plan_id,
                turn_result=turn_res,
                snap_color=snap_color,
                snap_depth=snap_depth,
                snap_dets=snap_dets,
                candidates=candidates,
                planned_poses=planned_poses,
                raw_poses=raw_poses,
                chosen_planner=chosen_planner,
                status="failed" if plan_err else "pending",
                error=plan_err,
                created_at=time.strftime("%H:%M:%S"),
            )
            with self._state_lock:
                self._pending = rec
                self._planned_poses = dict(planned_poses)
                self._planned_grasp_overlay = raw_poses.get("best_grasp")
                self._planned_place_pixel = raw_poses.get("place_pixel")

        assistant_msg = ap.reply
        if plan_err:
            assistant_msg += f"\n（⚠️ 位姿规划失败：{plan_err}）"

        assistant_entry = {
            "role": "assistant",
            "content": assistant_msg,
            "action": ap.action,
            "plan_id": plan_id,
            "latency_s": round(ap.latency_s, 2),
            "preset": turn_res.grasp_plan.policy_plan.preset_name if turn_res.grasp_plan else None,
            "strategy": turn_res.grasp_plan.policy_plan.grasp_strategy if turn_res.grasp_plan else None,
            "ts": time.strftime("%H:%M:%S"),
        }
        with self._state_lock:
            self._chat_history.append(assistant_entry)

        # Auto-execute only when operator explicitly turned off confirmation AND planning succeeded
        if ap.action != "chat" and not plan_err and not self.require_confirmation and plan_id is not None:
            self.approve_pending_plan(plan_id)

        return {
            "assistant": assistant_entry,
            "plan_id": plan_id,
            "action": ap.action,
            "error": plan_err,
            "state": self.get_public_state(),
        }

    def _compute_action_poses(
        self,
        turn_res: ChatTurnPlanResult,
        snap_color: np.ndarray,
        snap_depth: Optional[np.ndarray],
        snap_dets: list[Any],
    ) -> Tuple[Dict[str, Optional[Dict[str, float]]], Dict[str, Any], str]:
        ap = turn_res.action_plan
        gp = turn_res.grasp_plan

        if self.mock_hardware:
            poses_raw: Dict[str, Any] = {}
            planned: Dict[str, Optional[Dict[str, float]]] = {}
            if ap.action in ("grasp", "pick_and_place"):
                is_cup = gp is not None and "cup" in gp.assessment.target_name.lower()
                gx, gy, gz = (0.44, -0.02, 0.082) if is_cup else (0.40, 0.06, 0.055)
                pitch = 0.35 if (gp and gp.policy_plan.grasp_strategy == "upright_side_grasp") else 1.25
                grasp6d = (gx, gy, gz, 0.0, pitch, 0.0)
                pre6d = (gx - 0.08, gy, gz + 0.03, 0.0, pitch, 0.0)
                retreat6d = (gx, gy, gz + 0.10, 0.0, pitch, 0.0)
                poses_raw.update({"grasp6d": grasp6d, "pre6d": pre6d, "retreat6d": retreat6d})
                planned.update(
                    {
                        "pregrasp": _pose6d_tuple_to_dict(pre6d),
                        "grasp": _pose6d_tuple_to_dict(grasp6d),
                        "retreat": _pose6d_tuple_to_dict(retreat6d),
                    }
                )
            if ap.action in ("pick_and_place", "place"):
                if ap.place_offset_xyz_m is not None:
                    base_xy = poses_raw.get("grasp6d", (0.38, 0.0, 0.10))[:2]
                    px = base_xy[0] + ap.place_offset_xyz_m[0]
                    py = base_xy[1] + ap.place_offset_xyz_m[1]
                    pz = max(0.06, 0.10 + ap.place_offset_xyz_m[2])
                else:
                    px, py, pz = 0.38, -0.14, 0.10
                place6d = (px, py, pz, 0.0, 0.7, 0.0)
                pre_place6d = (px, py, pz + 0.08, 0.0, 0.7, 0.0)
                poses_raw.update({"place6d": place6d, "pre_place6d": pre_place6d, "place_pixel": self._mock_tray_pos})
                planned.update(
                    {
                        "pre_place": _pose6d_tuple_to_dict(pre_place6d),
                        "place": _pose6d_tuple_to_dict(place6d),
                    }
                )
            planner_lbl = "SideCup(Mock)" if (gp and gp.policy_plan.grasp_strategy == "upright_side_grasp") else "AnyGrasp(Mock)"
            # Render synthetic 3D point cloud + mock grasp fork for Web UI visualization
            from types import SimpleNamespace

            mock_best = None
            if ap.action in ("grasp", "pick_and_place"):
                is_cup = gp is not None and "cup" in gp.assessment.target_name.lower()
                t_cam = np.array([-0.06, 0.02, 0.435] if is_cup else [0.09, 0.04, 0.51], dtype=np.float64)
                mock_best = SimpleNamespace(
                    translation=t_cam,
                    rotation_matrix=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
                    width=0.065 if is_cup else 0.052,
                    depth=0.025,
                    score=0.94,
                )
            mock_place_cam = (
                np.array([0.16, -0.01, 0.56], dtype=np.float64) if ap.action in ("pick_and_place", "place") else None
            )
            self._update_pointcloud_from_rgbd(
                snap_color,
                snap_depth,
                best_grasp=mock_best,
                place_center_cam=mock_place_cam,
                planner_name=planner_lbl,
                target_name=gp.assessment.target_name if gp else (ap.place_target_name or ""),
            )
            return planned, poses_raw, planner_lbl

        # Real hardware 6-DoF grasp & place planning
        if self._robot is None or self._T_hand_eye is None or self._K is None or snap_depth is None:
            raise RuntimeError("Real robot / hand-eye calibration / depth frame not available.")

        from ..robot_runtime.core.ik_planner import select_executable_grasp
        from ..robot_runtime.drivers.robot.grasp_driver import GRIPPER_MAX_DISTANCE_M
        from ..robot_runtime.utils.camera_utils import compose_cam_to_base_transform
        from ..robot_runtime.utils.cup_grasp_utils import plan_upright_cylinder_grasp
        from ..robot_runtime.utils.place_utils import (
            build_place_poses,
            detection_center_cam,
            validate_base_pose,
            validate_target_container_separation,
        )

        cfg = self.hw_cfg
        gp_cfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
        ag_cfg = cfg.get("anygrasp", {})
        safety_cfg = ag_cfg.get("safety", {})
        place_cfg = cfg.get("place", {})
        pre_off = float(gp_cfg.get("pregrasp_offset_m", 0.08))
        ret_off = float(gp_cfg.get("retreat_offset_m", pre_off))
        ins_depth = float(gp_cfg.get("insertion_depth_m", 0.02))
        min_z = float(gp_cfg.get("min_base_z_m", 0.01))
        max_ik = int(gp_cfg.get("max_ik_candidates", 20))
        min_depth = float(ag_cfg.get("min_depth", 0.05))
        max_depth = float(ag_cfg.get("max_depth", 1.0))

        T_cam2base = compose_cam_to_base_transform(self._robot.get_tcp_pose(), self._T_hand_eye, cfg)
        poses_raw = {}
        planned = {}
        chosen_planner = self.estimator
        est_res_for_viz = None
        best_for_viz = None
        place_center_cam_for_viz: Optional[np.ndarray] = None
        viz_target_name = gp.assessment.target_name if gp else (ap.place_target_name or "")

        if ap.action in ("grasp", "pick_and_place"):
            if gp is None:
                raise RuntimeError("Missing grasp assessment from VLM.")
            sel_det = (
                snap_dets[gp.selected_candidate.candidate_id]
                if (gp.selected_candidate is not None and gp.selected_candidate.candidate_id < len(snap_dets))
                else None
            )
            target_label = sel_det.class_name if sel_det is not None else gp.assessment.target_name
            preferred_approach = T_cam2base[:3, :3].T @ np.array([0.0, 0.0, -1.0])

            with self._est_lock:
                if self.estimator == "anygrasp":
                    est_res = self._est_mod.infer_frame(
                        self._est_net,
                        snap_color,
                        snap_depth,
                        self._K,
                        cfg=ag_cfg,
                        min_depth=min_depth,
                        max_depth=max_depth,
                        yolo_model=self._yolo_model,
                        yolo_opts=self._yolo_opts,
                        target_class=target_label,
                        target_margin_px=int(ag_cfg.get("target_margin_px", 12)),
                        target_expand_ratio=float(ag_cfg.get("target_expand_ratio", 1.35)),
                        max_grasp_width_m=GRIPPER_MAX_DISTANCE_M,
                        preferred_approach_cam=preferred_approach,
                        build_o3d=False,
                    )
                else:
                    gn_cfg = cfg.get("graspnet", {})
                    est_res = self._est_mod.infer_frame(
                        self._est_net,
                        snap_color,
                        snap_depth,
                        self._K,
                        num_point=int(gn_cfg.get("num_point", 20000)),
                        min_depth=min_depth,
                        max_depth=max_depth,
                        collision_thresh=float(gn_cfg.get("collision_thresh", 0.01)),
                        voxel_size=0.005,
                        yolo_model=self._yolo_model,
                        yolo_opts=self._yolo_opts,
                        target_class=target_label,
                        target_margin_px=int(gn_cfg.get("target_margin_px", 12)),
                        target_expand_ratio=float(gn_cfg.get("target_expand_ratio", 1.35)),
                        max_grasp_width_m=GRIPPER_MAX_DISTANCE_M,
                        build_o3d=False,
                    )

            selected_exec = None
            if gp.policy_plan.grasp_strategy == "upright_side_grasp" and sel_det is not None:
                selected_exec = plan_upright_cylinder_grasp(
                    self._robot.ik_checker,
                    est_res.raw_cloud,
                    sel_det,
                    self._K,
                    T_cam2base,
                    snap_color.shape[:2],
                    pregrasp_offset_m=pre_off,
                    retreat_offset_m=ret_off,
                    min_base_z_m=min_z,
                    max_gripper_width_m=GRIPPER_MAX_DISTANCE_M,
                    safety_cfg=safety_cfg,
                    side_cfg=cfg.get("grasp_pipeline", {}).get("upright_side_grasp", {}),
                )
                if selected_exec is not None:
                    chosen_planner = "SideCup"

            if selected_exec is None and est_res.best is not None:
                selected_exec = select_executable_grasp(
                    self._robot.ik_checker,
                    est_res.grasps,
                    T_cam2base,
                    pre_off,
                    ret_off,
                    ins_depth,
                    min_z,
                    anygrasp_safety=safety_cfg if self.estimator == "anygrasp" else None,
                    already_nms=est_res.already_nms,
                    max_ik_candidates=max_ik,
                )
            if selected_exec is None:
                raise RuntimeError(f"未找到满足 IK 与安全工作区要求的抓取位姿（目标：{target_label}）。")

            best, grasp6d, pre6d, retreat6d = selected_exec
            est_res_for_viz = est_res
            best_for_viz = best
            viz_target_name = target_label
            poses_raw.update({"best_grasp": best, "grasp6d": grasp6d, "pre6d": pre6d, "retreat6d": retreat6d})
            planned.update(
                {
                    "pregrasp": _pose6d_tuple_to_dict(pre6d),
                    "grasp": _pose6d_tuple_to_dict(grasp6d),
                    "retreat": _pose6d_tuple_to_dict(retreat6d),
                }
            )

        if ap.action in ("pick_and_place", "place"):
            place_det = (
                snap_dets[turn_res.place_candidate.candidate_id]
                if (turn_res.place_candidate is not None and turn_res.place_candidate.candidate_id < len(snap_dets))
                else None
            )
            if place_det is not None:
                center_cam = detection_center_cam(
                    place_det,
                    snap_depth,
                    self._K,
                    min_depth_m=min_depth,
                    max_depth_m=max_depth,
                    depth_quantile=float(place_cfg.get("container_depth_quantile", 0.5)),
                    use_mask_centroid=bool(place_cfg.get("use_mask_centroid", True)),
                )
                place_center_cam_for_viz = center_cam
                # Auto-adapt release height above tall containers (e.g. placing a toy INTO a paper cup!)
                eff_place_cfg = dict(place_cfg)
                try:
                    d_m = snap_depth.astype(np.float32) / 1000.0
                    m_valid = (place_det.mask > 0) & np.isfinite(d_m) & (d_m > min_depth) & (d_m < max_depth)
                    if int(m_valid.sum()) >= 30:
                        vs, us = np.nonzero(m_valid)
                        zs = d_m[vs, us]
                        xs = (us - float(self._K[0, 2])) * zs / float(self._K[0, 0])
                        ys = (vs - float(self._K[1, 2])) * zs / float(self._K[1, 1])
                        pts_c = np.stack([xs, ys, zs], axis=-1)
                        pts_b = (T_cam2base[:3, :3] @ pts_c.T).T + T_cam2base[:3, 3]
                        z_rim = float(np.percentile(pts_b[:, 2], 95))
                        if z_rim > 0.05:
                            eff_place_cfg["height_m"] = max(
                                float(place_cfg.get("height_m", 0.10)),
                                min(0.24, z_rim + 0.035),
                            )
                except Exception:
                    pass
                place6d, pre_place6d, _ = build_place_poses(center_cam, T_cam2base, eff_place_cfg)
                bx1, by1, bx2, by2 = place_det.bbox_xyxy
                poses_raw["place_pixel"] = ((bx1 + bx2) // 2, (by1 + by2) // 2)
            elif ap.place_offset_xyz_m is not None:
                ref_pose = poses_raw.get("grasp6d")
                if ref_pose is None:
                    ref_pose = self._last_grasp_pose
                if ref_pose is None:
                    t = self._tcp_pose
                    ref_pose = (t["x"], t["y"], max(0.08, float(place_cfg.get("height_m", 0.10))))
                dx, dy, dz = ap.place_offset_xyz_m
                px = float(ref_pose[0]) + dx
                py = float(ref_pose[1]) + dy
                pz = max(float(place_cfg.get("height_m", 0.10)), float(ref_pose[2]) + dz)
                rpy = place_cfg.get("orientation_rpy", [0.0, 0.7, 0.0])
                pre_off_p = float(place_cfg.get("pre_place_offset_m", 0.08))
                place6d = (px, py, pz, float(rpy[0]), float(rpy[1]), float(rpy[2]))
                pre_place6d = (px, py, pz + pre_off_p, float(rpy[0]), float(rpy[1]), float(rpy[2]))
            elif ap.action == "place" and self._last_grasp_pose is not None:
                # "放下纸杯 / 放回原位": gracefully return the held object to its original grasp location
                gx, gy, gz, grx, gry, grz = self._last_grasp_pose
                pz = max(min_z + 0.03, float(gz) + 0.015)
                pre_off_p = float(place_cfg.get("pre_place_offset_m", 0.08))
                place6d = (float(gx), float(gy), pz, float(grx), float(gry), float(grz))
                pre_place6d = (float(gx), float(gy), pz + pre_off_p, float(grx), float(gry), float(grz))
            else:
                raise RuntimeError("未检测到目标放置容器，且未指定相对放置偏移量。")

            validate_base_pose(pre_place6d, safety_cfg, min_base_z_m=min_z, name="pre_place")
            validate_base_pose(place6d, safety_cfg, min_base_z_m=min_z, name="place")
            if "grasp6d" in poses_raw:
                validate_target_container_separation(poses_raw["grasp6d"], place6d, min_horizontal_distance_m=0.05)

            ik_ok, _, _ = self._robot.ik_checker.check_chain([pre_place6d, place6d])
            if not ik_ok:
                raise RuntimeError("放置点位姿超出 Pinocchio IK 可达范围。")

            poses_raw.update({"place6d": place6d, "pre_place6d": pre_place6d})
            planned.update(
                {
                    "pre_place": _pose6d_tuple_to_dict(pre_place6d),
                    "place": _pose6d_tuple_to_dict(place6d),
                }
            )

        # Render & pin planned 3D Point Cloud + AnyGrasp/SideCup candidate & selected grasp forks for Web UI!
        try:
            cand_g = getattr(est_res_for_viz, "grasps", None) if est_res_for_viz is not None else None
            with self._state_lock:
                self._live_grasps = cand_g
                self._live_best_grasp = best_for_viz
                self._live_place_cam = place_center_cam_for_viz
                self._live_pc_planner = chosen_planner
                self._live_pc_target = viz_target_name
                self._plan_viz_hold_until = time.monotonic() + 8.0

            if est_res_for_viz is not None and getattr(est_res_for_viz, "raw_cloud", None) is not None and len(est_res_for_viz.raw_cloud) > 20:
                pts_viz = np.asarray(est_res_for_viz.raw_cloud, dtype=np.float32)
                cols_viz = sample_colors_for_cloud(pts_viz, snap_color, self._K)
                self._encode_and_store_pointcloud(
                    pts_viz,
                    cols_viz,
                    best_grasp=best_for_viz,
                    candidate_grasps=cand_g,
                    place_center_cam=place_center_cam_for_viz,
                    planner_name=chosen_planner,
                    target_name=viz_target_name,
                )
            else:
                self._update_pointcloud_from_rgbd(
                    snap_color,
                    snap_depth,
                    best_grasp=best_for_viz,
                    candidate_grasps=cand_g,
                    place_center_cam=place_center_cam_for_viz,
                    planner_name=chosen_planner,
                    target_name=viz_target_name,
                )
        except Exception as exc:
            self.log("warn", f"Point-cloud visualization render skipped: {exc}")

        return planned, poses_raw, chosen_planner

    # ------------------------------------------------------------------
    # Plan Approval, Cancellation & Direct Safe Robot Controls
    # ------------------------------------------------------------------
    def approve_pending_plan(self, plan_id: Optional[str] = None) -> Dict[str, Any]:
        with self._state_lock:
            rec = self._pending
            if rec is None:
                raise ValueError("当前没有待确认的执行计划。")
            if plan_id and rec.plan_id != plan_id:
                raise ValueError(f"计划 ID 不匹配（期望 {rec.plan_id}，收到 {plan_id}）。")
            if rec.status not in ("pending",):
                raise ValueError(f"当前计划状态为 {rec.status}，无法重复执行。")
            if self._busy:
                raise RuntimeError("机械臂正在执行动作，请等待完成后再操作。")
            rec.status = "running"
            self._busy = True
            self._robot_status_str = f"executing: {rec.turn_result.action_plan.action}"

        worker = threading.Thread(
            target=self._execute_plan_worker,
            args=(rec,),
            name=f"vlm-exec-{rec.plan_id}",
            daemon=True,
        )
        worker.start()
        return {"ok": True, "plan_id": rec.plan_id, "status": "running"}

    def cancel_pending_plan(self) -> Dict[str, Any]:
        with self._state_lock:
            if self._pending is not None and self._pending.status == "pending":
                self._pending.status = "cancelled"
                self._planned_grasp_overlay = None
                self._planned_place_pixel = None
                self._chat_history.append(
                    {"role": "assistant", "content": "已取消本次动作计划，机械臂保持原地不动。", "ts": time.strftime("%H:%M:%S")}
                )
        self.log("info", "Operator cancelled pending motion plan.")
        return {"ok": True}

    def execute_direct_action(self, action: str) -> Dict[str, Any]:
        act = str(action).strip().lower()
        if act not in ("move_ready", "release", "safe_home"):
            raise ValueError(f"Unsupported direct action: {act}")
        with self._state_lock:
            if self._busy:
                raise RuntimeError("机械臂正在执行其他动作，请稍候。")
            self._busy = True
            self._robot_status_str = f"executing: {act}"

        def _run() -> None:
            try:
                with self._motion_lock:
                    self._run_utility_motion(act)
                self.log("info", f"Direct action completed: {act}")
            except Exception as exc:
                self.log("error", f"Direct action {act} failed: {exc}")
            finally:
                with self._state_lock:
                    self._busy = False
                    self._robot_status_str = "ready (mock)" if self.mock_hardware else "ready"

        threading.Thread(target=_run, name=f"vlm-direct-{act}", daemon=True).start()
        return {"ok": True, "action": act}

    def _run_utility_motion(self, action: str) -> None:
        if self.mock_hardware:
            time.sleep(0.35)
            with self._state_lock:
                if action == "release":
                    self._holding = False
                    self._held_object = None
                    self._gripper_state["position_mm"] = 85.0
                elif action == "move_ready":
                    self._tcp_pose = {
                        "x": 0.30, "y": 0.0, "z": 0.30,
                        "roll": 0.0, "pitch": 0.70, "yaw": 0.0,
                        "roll_deg": 0.0, "pitch_deg": 40.1, "yaw_deg": 0.0,
                    }
                elif action == "safe_home":
                    self._holding = False
                    self._held_object = None
                    self._gripper_state["position_mm"] = 85.0
                    self._tcp_pose = {
                        "x": 0.18, "y": 0.0, "z": 0.15,
                        "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                        "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0,
                    }
            return

        if self._robot is None:
            return
        from ..robot_runtime.core.robot_session import move_ready, wait_motion

        if action == "release":
            self._robot.grasp_driver.open_gripper()
            with self._state_lock:
                self._holding = False
                self._held_object = None
        elif action == "move_ready":
            move_ready(
                self._robot.controller,
                self._robot.ready_cfg,
                arm=self._robot.arm,
                n_joints=self._robot.n_joints,
            )
        elif action == "safe_home":
            # Smoothly open gripper if holding, then execute SDK minimum-jerk safe_home() to zero
            try:
                if self._robot.grasp_driver.is_holding():
                    self._robot.grasp_driver.open_gripper()
            except Exception:
                pass
            with self._state_lock:
                self._holding = False
                self._held_object = None
            if hasattr(self._robot.controller, "safe_home"):
                self._robot.controller.safe_home(max_vel=0.5)
            elif hasattr(self._robot.controller, "move_to_zero"):
                self._robot.controller.move_to_zero(duration=3.0)
                wait_motion(self._robot.controller, 3.0, arm=self._robot.arm, n_joints=self._robot.n_joints)
            else:
                move_ready(
                    self._robot.controller,
                    self._robot.ready_cfg,
                    arm=self._robot.arm,
                    n_joints=self._robot.n_joints,
                )

    def _execute_plan_worker(self, rec: PendingActionRecord) -> None:
        ap = rec.turn_result.action_plan
        gp = rec.turn_result.grasp_plan
        try:
            with self._motion_lock:
                if self.dry_run:
                    self.log("info", f"[DRY-RUN] Simulated approval of action={ap.action} (no physical motion).")
                    time.sleep(0.4)
                    summary = f"🧪 Dry-Run 验证通过（未驱动真机）：action={ap.action}。"
                    rec.status = "completed"
                elif ap.action in ("release", "move_ready", "safe_home"):
                    self._run_utility_motion(ap.action)
                    summary = f"✅ 已完成动作：`{ap.action}`。"
                    rec.status = "completed"
                elif self.mock_hardware:
                    summary = self._execute_mock_manipulation(rec)
                    rec.status = "completed"
                else:
                    summary = self._execute_real_manipulation(rec)
                    rec.status = "completed"

            with self._state_lock:
                self._chat_history.append(
                    {"role": "assistant", "content": summary, "ts": time.strftime("%H:%M:%S"), "system_event": True}
                )
        except Exception as exc:
            rec.status = "failed"
            rec.error = str(exc)
            self.log("error", f"Execution failed: {exc}")
            with self._state_lock:
                self._chat_history.append(
                    {"role": "assistant", "content": f"❌ 执行失败：{exc}", "ts": time.strftime("%H:%M:%S"), "system_event": True}
                )
        finally:
            with self._state_lock:
                self._busy = False
                self._planned_grasp_overlay = None
                self._planned_place_pixel = None
                self._robot_status_str = "ready (mock)" if self.mock_hardware else "ready"

    def _execute_mock_manipulation(self, rec: PendingActionRecord) -> str:
        ap = rec.turn_result.action_plan
        gp = rec.turn_result.grasp_plan
        raw = rec.raw_poses

        def _animate_to(pose: Tuple[float, ...], steps: int = 8) -> None:
            start = (self._tcp_pose["x"], self._tcp_pose["y"], self._tcp_pose["z"], self._tcp_pose["roll"], self._tcp_pose["pitch"], self._tcp_pose["yaw"])
            for k in range(1, steps + 1):
                u = 0.5 - 0.5 * math.cos(math.pi * k / steps)
                interp = tuple(start[i] + u * (pose[i] - start[i]) for i in range(6))
                with self._state_lock:
                    self._tcp_pose = _pose6d_tuple_to_dict(interp) or self._tcp_pose
                time.sleep(0.05)

        if ap.action == "grasp" and gp is not None:
            _animate_to(raw["pre6d"])
            _animate_to(raw["grasp6d"])
            with self._state_lock:
                self._active_preset = gp.policy_plan.preset_name
                self._holding = True
                self._held_object = gp.assessment.target_name
                self._gripper_state["position_mm"] = 58.5
            _animate_to(raw["retreat6d"])
            _animate_to((0.30, 0.0, 0.30, 0.0, 0.70, 0.0))
            return f"✅ [Mock] 已成功抓取「{gp.assessment.target_name}」（力度 `{gp.policy_plan.preset_name}`，策略 `{gp.policy_plan.grasp_strategy}`）并回到准备位。"

        if ap.action == "pick_and_place" and gp is not None:
            _animate_to(raw["pre6d"])
            _animate_to(raw["grasp6d"])
            with self._state_lock:
                self._active_preset = gp.policy_plan.preset_name
                self._holding = True
                self._held_object = gp.assessment.target_name
                self._gripper_state["position_mm"] = 58.5
            _animate_to(raw["retreat6d"])
            _animate_to(raw["pre_place6d"])
            _animate_to(raw["place6d"])
            with self._state_lock:
                self._holding = False
                self._held_object = None
                self._gripper_state["position_mm"] = 84.0
                if "cup" in gp.assessment.target_name.lower():
                    self._mock_cup_pos = self._mock_tray_pos
                elif "block" in gp.assessment.target_name.lower():
                    self._mock_block_pos = self._mock_tray_pos
            _animate_to(raw["pre_place6d"])
            _animate_to((0.30, 0.0, 0.30, 0.0, 0.70, 0.0))
            dest = rec.turn_result.place_candidate.label if rec.turn_result.place_candidate else (ap.place_target_name or "目标位置")
            return f"✅ [Mock] 已完成抓取并放置：「{gp.assessment.target_name}」 -> 「{dest}」（力度 `{gp.policy_plan.preset_name}`）。"

        if ap.action == "place":
            _animate_to(raw["pre_place6d"])
            _animate_to(raw["place6d"])
            with self._state_lock:
                obj_name = self._held_object or "物体"
                self._holding = False
                self._held_object = None
                self._gripper_state["position_mm"] = 84.0
            _animate_to(raw["pre_place6d"])
            _animate_to((0.30, 0.0, 0.30, 0.0, 0.70, 0.0))
            dest = rec.turn_result.place_candidate.label if rec.turn_result.place_candidate else (ap.place_target_name or "目标位置")
            return f"✅ [Mock] 已将「{obj_name}」平稳放到「{dest}」并回到准备位。"

        return "✅ [Mock] 动作完成。"

    def _execute_real_manipulation(self, rec: PendingActionRecord) -> str:
        from ..robot_runtime.core.robot_session import (
            execute_grasp_sequence,
            execute_pick_and_place_sequence,
            move_ready,
            wait_motion,
        )

        ap = rec.turn_result.action_plan
        gp = rec.turn_result.grasp_plan
        raw = rec.raw_poses
        cfg = self.hw_cfg
        gp_cfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
        place_cfg = cfg.get("place", {})
        motion_cfg = {
            "pregrasp_duration_s": float(gp_cfg.get("pregrasp_duration_s", 2.5)),
            "grasp_duration_s": float(gp_cfg.get("grasp_duration_s", 2.0)),
            "retreat_duration_s": float(gp_cfg.get("retreat_duration_s", 2.0)),
            "ready_duration_s": float(gp_cfg.get("ready_duration_s", 3.0)),
        }

        if ap.action == "grasp" and gp is not None:
            self.pipeline.apply_to_grasp_driver(self._robot.grasp_driver, gp, policy_cfg=self.vlm_config.policy)
            prev_res = getattr(self._robot.grasp_driver, "last_grasp_result", None)
            seq_ok = execute_grasp_sequence(
                self._robot.controller,
                self._robot.grasp_driver,
                raw["grasp6d"],
                raw["pre6d"],
                raw["retreat6d"],
                self._robot.ready_cfg,
                motion_cfg=motion_cfg,
                dry_run=False,
                confirm_motion=False,
                arm=self._robot.arm,
                n_joints=self._robot.n_joints,
            )
            cur_res = getattr(self._robot.grasp_driver, "last_grasp_result", None)
            still_hold = bool(self._robot.grasp_driver.is_holding()) if seq_ok else False
            with self._state_lock:
                self._holding = still_hold
                self._held_object = gp.assessment.target_name if still_hold else None
                if still_hold and "grasp6d" in raw:
                    self._last_grasp_pose = tuple(float(v) for v in raw["grasp6d"])
            entry = None
            if cur_res is not None and cur_res is not prev_res:
                ctrl = getattr(self._robot.grasp_driver, "_controller", None)
                rd = getattr(self._robot.grasp_driver, "latest_tactile_reading", None)
                payload_est = getattr(self._robot.grasp_driver, "last_payload_estimate", None)
                measured_w = (
                    float(payload_est.estimated_weight_n)
                    if payload_est is not None and getattr(payload_est, "valid", False)
                    else None
                )
                entry = self.pipeline.record_execution_outcome(
                    gp,
                    cur_res,
                    getattr(self._robot.grasp_driver, "last_test_lift_result", None),
                    sequence_success=bool(seq_ok and still_hold),
                    transport_slip_recoveries=int(getattr(ctrl, "slip_recoveries", 0)) if ctrl else 0,
                    transport_slip_escalations=int(getattr(ctrl, "slip_escalations", 0)) if ctrl else 0,
                    final_preset_override=getattr(getattr(ctrl, "config", None), "preset_name", None) if ctrl else None,
                    final_force_override=float(rd.total_force) if rd is not None else None,
                    final_peak_taxel_override=float(rd.peak_taxel) if rd is not None else None,
                    final_force_n_override=rd.total_force_n if rd is not None else None,
                    measured_weight_n=measured_w,
                )
            if seq_ok and still_hold:
                preset_done = entry.final_preset if entry else gp.policy_plan.preset_name
                return f"✅ 已稳稳抓起「{gp.assessment.target_name}」（档位 `{gp.policy_plan.preset_name} -> {preset_done}`，经验已记录）。"
            return f"⚠️ 抓取「{gp.assessment.target_name}」未稳固持物（已记录经验），可调整目标或力度后重试。"

        if ap.action == "pick_and_place" and gp is not None:
            self.pipeline.apply_to_grasp_driver(self._robot.grasp_driver, gp, policy_cfg=self.vlm_config.policy)
            prev_res = getattr(self._robot.grasp_driver, "last_grasp_result", None)
            seq_ok = execute_pick_and_place_sequence(
                self._robot.controller,
                self._robot.grasp_driver,
                raw["grasp6d"],
                raw["pre6d"],
                raw["retreat6d"],
                raw["pre_place6d"],
                raw["place6d"],
                self._robot.ready_cfg,
                place_cfg,
                dry_run=False,
                confirm_motion=False,
                arm=self._robot.arm,
                n_joints=self._robot.n_joints,
            )
            cur_res = getattr(self._robot.grasp_driver, "last_grasp_result", None)
            with self._state_lock:
                self._holding = False
                self._held_object = None
            entry = None
            if cur_res is not None and cur_res is not prev_res:
                ctrl = getattr(self._robot.grasp_driver, "_controller", None)
                payload_est = getattr(self._robot.grasp_driver, "last_payload_estimate", None)
                measured_w = (
                    float(payload_est.estimated_weight_n)
                    if payload_est is not None and getattr(payload_est, "valid", False)
                    else None
                )
                entry = self.pipeline.record_execution_outcome(
                    gp,
                    cur_res,
                    getattr(self._robot.grasp_driver, "last_test_lift_result", None),
                    sequence_success=bool(seq_ok),
                    transport_slip_recoveries=int(getattr(ctrl, "slip_recoveries", 0)) if ctrl else 0,
                    transport_slip_escalations=int(getattr(ctrl, "slip_escalations", 0)) if ctrl else 0,
                    final_preset_override=getattr(getattr(ctrl, "config", None), "preset_name", None) if ctrl else None,
                    measured_weight_n=measured_w,
                )
            dest = rec.turn_result.place_candidate.label if rec.turn_result.place_candidate else (ap.place_target_name or "目标位置")
            if seq_ok:
                preset_done = entry.final_preset if entry else gp.policy_plan.preset_name
                return f"✅ 已完成抓取并放置：「{gp.assessment.target_name}」 -> 「{dest}」（档位 `{gp.policy_plan.preset_name} -> {preset_done}`）。"
            return f"⚠️ 抓取并放置流程中断（目标「{gp.assessment.target_name}」 -> 「{dest}」），机械臂已回到准备位。"

        if ap.action == "place":
            pre_dur = float(place_cfg.get("pre_place_duration_s", 2.0))
            pl_dur = float(place_cfg.get("place_duration_s", 1.2))
            rel_wait = float(place_cfg.get("release_wait_s", 0.5))
            if not self._robot.controller.move_to_traj(*raw["pre_place6d"], duration=pre_dur):
                raise RuntimeError("pre_place IK 执行失败")
            wait_motion(self._robot.controller, pre_dur, arm=self._robot.arm, n_joints=self._robot.n_joints)
            if not self._robot.controller.move_to_traj(*raw["place6d"], duration=pl_dur):
                raise RuntimeError("place IK 执行失败")
            wait_motion(self._robot.controller, pl_dur, arm=self._robot.arm, n_joints=self._robot.n_joints)
            self._robot.grasp_driver.open_gripper()
            time.sleep(rel_wait)
            with self._state_lock:
                obj_name = self._held_object or "物体"
                self._holding = False
                self._held_object = None
            if self._robot.controller.move_to_traj(*raw["pre_place6d"], duration=pl_dur):
                wait_motion(self._robot.controller, pl_dur, arm=self._robot.arm, n_joints=self._robot.n_joints)
            move_ready(self._robot.controller, self._robot.ready_cfg, arm=self._robot.arm, n_joints=self._robot.n_joints)
            dest = rec.turn_result.place_candidate.label if rec.turn_result.place_candidate else (ap.place_target_name or "目标位置")
            return f"✅ 已将「{obj_name}」平稳放到「{dest}」并回到准备位。"

        return "✅ 动作完成。"

    # ------------------------------------------------------------------
    # Runtime settings, backend switching & memory management
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Scheme 3 telemetry helpers & runtime settings
    # ------------------------------------------------------------------
    def _extract_probe_telemetry(self) -> Optional[Dict[str, Any]]:
        if self._robot is None or self._robot.grasp_driver is None:
            return None
        res = getattr(self._robot.grasp_driver, "last_grasp_result", None)
        pr = getattr(res, "probe_result", None) if res is not None else None
        if pr is None:
            return None
        return {
            "firmness_score": round(float(pr.firmness_score), 3),
            "relative_stiffness": round(float(pr.relative_stiffness), 3),
            "buckling_detected": bool(pr.buckling_detected),
            "relaxation_ratio": round(float(pr.relaxation_ratio), 4),
            "recommended_init_force": round(float(pr.recommended_init_force), 1),
            "recommended_max_hold_force": round(float(pr.recommended_max_hold_force), 1),
        }

    def _extract_payload_telemetry(self) -> Optional[Dict[str, Any]]:
        if self._robot is None or self._robot.grasp_driver is None:
            return None
        est = getattr(self._robot.grasp_driver, "last_payload_estimate", None)
        if est is None:
            return None
        if hasattr(est, "to_dict"):
            return est.to_dict()
        return None

    def switch_backend(self, backend_name: str) -> Dict[str, Any]:
        self.pipeline.switch_backend(backend_name)
        self._refresh_vlm_health(force=True)
        with self._state_lock:
            ok, detail = self._vlm_online, self._vlm_detail
        self.log("info", f"Switched VLM backend -> {self.pipeline.backend.name} ({detail})")
        return {"ok": ok, "backend": self.pipeline.backend.name, "model": self.pipeline.backend.model, "detail": detail}

    def update_settings(
        self,
        *,
        dry_run: Optional[bool] = None,
        require_confirmation: Optional[bool] = None,
        preset: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            if dry_run is not None:
                self.dry_run = bool(dry_run)
            if require_confirmation is not None:
                self.require_confirmation = bool(require_confirmation)
        if preset:
            p_enum = GraspPreset(str(preset).strip().lower())
            is_auto = p_enum == GraspPreset.AUTO
            self.pipeline.mapper.cfg.stepless_auto_mode = is_auto
            with self._state_lock:
                self._active_preset = p_enum.value
            if self._robot is not None and hasattr(self._robot.grasp_driver, "set_preset"):
                self._robot.grasp_driver.set_preset(p_enum)
            self.log("info", f"Active tactile preset switched to: {p_enum.value} (stepless_auto={is_auto})")
        return {
            "dry_run": self.dry_run,
            "require_confirmation": self.require_confirmation,
            "preset": self._active_preset,
            "stepless_auto": bool(self.pipeline.mapper.cfg.stepless_auto_mode),
        }

    def clear_chat(self) -> None:
        with self._state_lock:
            self._chat_history.clear()
            if self._pending is not None and self._pending.status == "pending":
                self._pending = None
                self._planned_poses.clear()

    def get_memory_entries(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in reversed(self.pipeline.memory.entries)]

    def clear_memory(self) -> None:
        self.pipeline.memory.clear()
        self.log("info", "Cleared GraspMemoryStore.")
