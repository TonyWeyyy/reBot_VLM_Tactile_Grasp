#!/usr/bin/env python3
"""Live Phase 3 VLM + RGB-D + AnyGrasp/SideCup + 6-Level Tactile Closed-Loop Runner.

Bridges `rebot_vlm_tactile_grasp` with sibling `rebot_grasp` and `rebot_tactile` (v2.0.0, CH343P/CP2102):
  1. Streams live Orbbec Gemini 2 RGB-D + YOLOE-26L-seg detections + live tactile HUD.
  2. Press [G] or [Space]:
       - Captures a depth-fused RGB-D snapshot and computes 3D metric dimensions (W/D/H cm)
         for every YOLOE candidate.
       - Sends Set-of-Mark numbered RGB + 3D dims + past tactile memory + instruction to the active VLM
         (`local` Qwen3-VL-32B / `dashscope` / `gemini` / `mock`).
       - Synthesizes a safety-clamped 6-level tactile `GraspConfig` + `TestLiftConfig` + grasp strategy
         (`upright_side_grasp` vs `AnyGrasp` / `GraspNet`).
       - Executes grasp + 2 cm micro test-lift (auto-escalating force if heavy object slips).
       - Persists measured stiffness & final steady hold force to `data/grasp_memory.json`.
  3. Press [I] to enter a new natural-language instruction live, [R] to unfreeze snapshot,
     [Q]/[Esc] to exit cleanly (always executes `safe_home()` before disabling brakeless motors!).

Usage:
    python3 scripts/run_vlm_grasp.py --backend local --instruction "轻轻拿走纸杯" --dry-run
    python3 scripts/run_vlm_grasp.py --backend local --instruction "轻轻拿走纸杯" --confirm-motion
    python3 scripts/run_vlm_grasp.py --backend dashscope --instruction "把水瓶抓起来" --dry-run
    python3 scripts/run_vlm_grasp.py --backend gemini --instruction "gently grab the paper cup" --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rebot_vlm_tactile_grasp import (  # noqa: E402
    CandidateObject,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
)


def _get_det_bbox(det: Any) -> Tuple[int, int, int, int]:
    box = getattr(det, "bbox_xyxy", None)
    if box is None:
        box = getattr(det, "bbox")
    return tuple(int(v) for v in box)  # type: ignore[return-value]


def _estimate_candidate_3d_dims_cm(
    det: Any,
    depth_mm: Optional[np.ndarray],
    K: np.ndarray,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Estimate rough (width_cm, depth_cm, height_cm) for a YOLOE detection from aligned depth_mm."""
    if depth_mm is None or K is None:
        return None, None, None
    h, w = depth_mm.shape[:2]
    x1, y1, x2, y2 = _get_det_bbox(det)
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return None, None, None

    roi_mm = depth_mm[y1:y2, x1:x2].astype(np.float64)
    # Convert mm -> m (if depth is already in meters, values will be < 5.0)
    roi_m = roi_mm / 1000.0 if float(np.nanmax(roi_mm)) > 10.0 else roi_mm
    if getattr(det, "mask", None) is not None and det.mask.shape == depth_mm.shape:
        roi_mask = det.mask[y1:y2, x1:x2] > 0
        valid = roi_m[roi_mask & np.isfinite(roi_m) & (roi_m > 0.05) & (roi_m < 1.5)]
    else:
        valid = roi_m[np.isfinite(roi_m) & (roi_m > 0.05) & (roi_m < 1.5)]
    if valid.size < 15:
        return None, None, None

    z_med = float(np.median(valid))
    z_span = float(np.percentile(valid, 90) - np.percentile(valid, 10))
    fx = float(K[0, 0]) if float(K[0, 0]) > 1e-3 else 600.0
    fy = float(K[1, 1]) if float(K[1, 1]) > 1e-3 else 600.0
    width_cm = ((x2 - x1) * z_med / fx) * 100.0
    height_cm = ((y2 - y1) * z_med / fy) * 100.0
    depth_cm = max(1.0, z_span * 100.0)
    return width_cm, depth_cm, height_cm


def detections_to_candidates(
    detections: Sequence[Any],
    depth_mm: Optional[np.ndarray],
    K: np.ndarray,
) -> List[CandidateObject]:
    out: List[CandidateObject] = []
    for idx, det in enumerate(detections):
        w_cm, d_cm, h_cm = _estimate_candidate_3d_dims_cm(det, depth_mm, K)
        x1, y1, x2, y2 = _get_det_bbox(det)
        out.append(
            CandidateObject(
                candidate_id=idx,
                label=str(det.class_name),
                confidence=float(det.conf),
                bbox_xyxy=(x1, y1, x2, y2),
                width_cm=w_cm,
                depth_cm=d_cm,
                height_cm=h_cm,
            )
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Phase 3 VLM + 6-Level Tactile Closed-Loop Grasp Runner")
    p.add_argument("--vlm-config", default=None, help="Path to vlm_grasp.yaml")
    p.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default=None)
    p.add_argument("--model", default=None, help="Override VLM model name")
    p.add_argument("--base-url", default=None, help="Override OpenAI-compatible VLM base_url")
    p.add_argument("--instruction", default="轻轻拿走桌上的目标物体", help="Natural-language grasp instruction")
    p.add_argument("--hardware-config", default=None, help="Path to standalone robot_hardware.yaml")
    p.add_argument("--estimator", choices=("anygrasp", "graspnet"), default="anygrasp")
    p.add_argument("--warmup", type=int, default=15, help="Camera warm-up frames")
    p.add_argument("--dry-run", action="store_true", help="Plan with VLM + AnyGrasp/IK without moving arm")
    p.add_argument("--move-ready", action="store_true", help="Move to ready observation pose in dry-run mode")
    p.add_argument("--confirm-motion", action="store_true", help="Require typing YES before arm/gripper motion")
    p.add_argument("--stepless-auto", action="store_true", help="Enable Scheme 3 stepless AUTO + GraspPrior + gravity feedforward")
    p.add_argument("--no-tactile", action="store_true", help="Disable SEN0705 tactile sensors")
    return p.parse_args()


def main() -> int:
    import cv2

    args = parse_args()
    vlm_cfg = VLMGraspConfig.from_yaml(
        args.vlm_config,
        backend_override=args.backend,
        model_override=args.model,
        base_url_override=args.base_url,
    )
    if args.stepless_auto:
        vlm_cfg.policy.stepless_auto_mode = True
    pipeline = VLMTactileGraspPipeline(vlm_cfg)
    ok_vlm, vlm_msg = pipeline.backend.health_check()
    print(f"[VLM] Backend check: {'OK' if ok_vlm else 'WARN'} -> {vlm_msg}")

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype")

    from rebot_vlm_tactile_grasp.robot_runtime.core.ik_planner import (
        select_executable_grasp as _select_executable_grasp,
    )
    from rebot_vlm_tactile_grasp.robot_runtime.core.robot_session import RobotSession, execute_grasp_sequence
    from rebot_vlm_tactile_grasp.robot_runtime.drivers.camera import make_camera
    from rebot_vlm_tactile_grasp.robot_runtime.drivers.robot.grasp_driver import GRIPPER_MAX_DISTANCE_M
    from rebot_vlm_tactile_grasp.robot_runtime.utils.camera_utils import (
        compose_cam_to_base_transform,
        load_config,
        load_hand_eye,
    )
    from rebot_vlm_tactile_grasp.robot_runtime.utils.cup_grasp_utils import plan_upright_cylinder_grasp
    from rebot_vlm_tactile_grasp.robot_runtime.utils.visualization import (
        draw_best_grasp_projection,
        draw_detections_overlay,
        draw_status,
        draw_tactile_hud,
    )
    from rebot_vlm_tactile_grasp.robot_runtime.utils.yolo_utils import detect_objects, load_yolo as load_yolo_from_config

    import time as _time

    class FpsMeter:
        def __init__(self) -> None:
            self._t = _time.monotonic()
            self._fps = 0.0

        def tick(self) -> float:
            now = _time.monotonic()
            dt = max(1e-3, now - self._t)
            self._t = now
            inst = 1.0 / dt
            self._fps = 0.85 * self._fps + 0.15 * inst if self._fps > 0 else inst
            return self._fps

    hw_cfg_path = (
        Path(args.hardware_config).expanduser().resolve()
        if args.hardware_config
        else vlm_cfg.resolve_path(vlm_cfg.integration.get("hardware_config", "configs/robot_hardware.yaml"))
    )
    cfg = load_config(hw_cfg_path)
    cam_cfg = cfg["camera"]
    anygrasp_cfg = dict(cfg.get("anygrasp", {}))
    graspnet_cfg = dict(cfg.get("graspnet", {}))
    anygrasp_safety = dict(anygrasp_cfg.get("safety", {}))
    anygrasp_safety["max_gripper_width"] = min(
        GRIPPER_MAX_DISTANCE_M,
        float(anygrasp_cfg.get("max_gripper_width", GRIPPER_MAX_DISTANCE_M)),
    )

    print(
        f"=== Init camera: {cam_cfg['type']} "
        f"{cam_cfg.get('color_width')}x{cam_cfg.get('color_height')}@{cam_cfg.get('fps')} ==="
    )
    cam = make_camera(cfg)
    robot = RobotSession(
        cfg,
        dry_run=args.dry_run,
        move_ready_in_dry_run=args.move_ready,
        init_ik=True,
        disable_tactile=args.no_tactile,
    )

    instruction = args.instruction
    window_name = f"reBot VLM+Tactile Grasp [{pipeline.backend.name}]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, int(cam_cfg.get("color_width", 1280)), int(cam_cfg.get("color_height", 720)))

    try:
        cam.open()
        cam.warm_up(args.warmup)
        K = cam.K.astype(np.float64)

        cam_type = str(cam_cfg.get("type", "")).lower()
        calib_dir = (cfg.get("calibration") or {}).get("calibration_dir")
        T_hand_eye, hand_eye_mode = load_hand_eye(PROJECT_ROOT, cam_type, calibration_dir=calib_dir)
        if T_hand_eye is None or hand_eye_mode != "eye_in_hand":
            print("[WARN] Hand-eye calibration unavailable; grasp execution disabled")
            T_hand_eye = None

        print("=== Load YOLO ===")
        yolo_model, yolo_opts = load_yolo_from_config(cfg, project_root=PROJECT_ROOT)

        print(f"=== Load estimator: {args.estimator} ===")
        if args.estimator == "anygrasp":
            from rebot_vlm_tactile_grasp.robot_runtime.utils import anygrasp_utils as est_mod

            net = est_mod.build_detector(anygrasp_cfg, None)
        else:
            from rebot_vlm_tactile_grasp.robot_runtime.utils import graspnet_utils as est_mod

            checkpoint = graspnet_cfg.get("checkpoint", "checkpoint-rs.tar")
            net = est_mod.build_net(checkpoint, 300)

        print("=== Init robot ===")
        robot.start()

        gp = cfg.get("grasp_pipeline", {}).get("grasp", {})
        est_cfg_cur = anygrasp_cfg if args.estimator == "anygrasp" else graspnet_cfg
        fusion_frames = max(1, int(gp.get("depth_fusion_frames", 3)))
        min_depth = float(est_cfg_cur.get("min_depth", 0.05))
        max_depth = float(est_cfg_cur.get("max_depth", 1.0))
        target_margin_px = int(est_cfg_cur.get("target_margin_px", 12))
        target_expand_ratio = float(est_cfg_cur.get("target_expand_ratio", 1.35))
        pre_off = float(gp.get("pregrasp_offset_m", 0.08))
        ret_off = float(gp.get("retreat_offset_m", pre_off))
        ins_depth = float(gp.get("insertion_depth_m", 0.02))
        min_z = float(gp.get("min_base_z_m", 0.01))
        max_ik = int(gp.get("max_ik_candidates", 20))
        motion_cfg = {
            "pregrasp_duration_s": float(gp.get("pregrasp_duration_s", 2.5)),
            "grasp_duration_s": float(gp.get("grasp_duration_s", 2.0)),
            "retreat_duration_s": float(gp.get("retreat_duration_s", 2.0)),
            "ready_duration_s": float(gp.get("ready_duration_s", 3.0)),
        }

        fps_meter = FpsMeter()
        frame_index = 0
        last_detections: list[Any] = []
        frozen = False
        last_display: Optional[np.ndarray] = None
        status = "live preview"

        print(f"\n[Ready] Instruction: {instruction!r}")
        print("[Keys] G/SPACE=VLM+Grasp  I=New Instruction  R=Resume Live  Q/ESC=Safe-Home & Exit\n")

        while True:
            color_bgr, depth_mm = cam.get_frame()
            if color_bgr is None or depth_mm is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue

            frame_index += 1
            fps_val = fps_meter.tick()

            if not frozen and yolo_model is not None and (frame_index == 1 or frame_index % int(yolo_opts["infer_every"]) == 0):
                try:
                    _, last_detections = detect_objects(yolo_model, color_bgr, yolo_opts)
                except Exception as exc:
                    last_detections = []
                    status = f"YOLO failed: {exc}"

            if frozen and last_display is not None:
                display = last_display.copy()
            else:
                display_base = (
                    draw_detections_overlay(color_bgr, last_detections, None, None)
                    if yolo_model is not None
                    else color_bgr
                )
                display = draw_status(
                    display_base,
                    f"LIVE {fps_val:.1f}fps | VLM={pipeline.backend.name} | {status}",
                    f"Cmd: {instruction[:48]} | Objects={len(last_detections)}",
                    title=window_name,
                )
            draw_tactile_hud(display, robot.grasp_driver)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                frozen = False
                last_display = None
                status = "live preview"
                continue
            if key in (ord("i"), ord("I")):
                new_cmd = input("\n[Instruction] 输入新的自然语言抓取指令: ").strip()
                if new_cmd:
                    instruction = new_cmd
                    print(f"[Instruction] Updated -> {instruction!r}")
                continue
            if key not in (ord("g"), ord("G"), ord(" ")):
                continue

            # 1) Capture depth-fused snapshot & fresh YOLO detections
            print(f"\n[G] Capturing ({fusion_frames} frames) for VLM + {args.estimator}...")
            snap_color, snap_depth = cam.get_fused_frame(fusion_frames)
            if snap_color is None or snap_depth is None:
                print("[G] Frame capture failed")
                continue

            snap_dets = list(last_detections)
            if yolo_model is not None:
                try:
                    _, snap_dets = detect_objects(yolo_model, snap_color, yolo_opts)
                    last_detections = snap_dets
                except Exception as exc:
                    print(f"[G] YOLO snapshot detection failed: {exc}")

            # 2) Build 3D-annotated Set-of-Mark candidate list & run VLM physical reasoning
            candidates = detections_to_candidates(snap_dets, snap_depth, K)
            print(
                f"[VLM] Querying {pipeline.backend.name} ({pipeline.backend.model}) "
                f"with {len(candidates)} candidate(s)..."
            )
            try:
                plan_res = pipeline.plan_grasp(snap_color, instruction, candidates=candidates, is_bgr=True)
            except Exception as exc:
                status = f"VLM failed: {exc}"
                print(f"[VLM] {status}")
                continue

            a = plan_res.assessment
            p = plan_res.policy_plan
            print(
                f"[VLM] ({a.latency_s:.2f}s) target='{a.target_name}' (#{a.selected_candidate_id}) | "
                f"material={a.material} | fragility={a.fragility_score}/5 | stiffness={a.estimated_stiffness} | "
                f"friction={a.surface_friction} | weight≈{a.estimated_weight_g:.0f}g | uncertain={a.contents_uncertain}"
            )
            print(
                f"[Policy] preset={p.preset_name} strategy={p.grasp_strategy} | "
                f"target_force={p.target_force:.0f} peak<={p.max_peak_taxel:.0f} "
                f"kp_scale={p.kp_scale:.2f} test_lift={p.enable_test_lift} (mem={p.memory_applied})"
            )
            print(f"[VLM Reason] {a.reasoning}")

            selected_det = (
                snap_dets[plan_res.selected_candidate.candidate_id]
                if (plan_res.selected_candidate is not None and plan_res.selected_candidate.candidate_id < len(snap_dets))
                else None
            )
            target_label = selected_det.class_name if selected_det is not None else a.target_name

            # 3) Run 6-DoF grasp estimation (AnyGrasp / GraspNet) guided by VLM's selected target
            T_cam2base = None
            preferred_approach_cam = None
            if T_hand_eye is not None:
                T_cam2base = compose_cam_to_base_transform(robot.get_tcp_pose(), T_hand_eye, cfg)
                if args.estimator == "anygrasp":
                    preferred_approach_cam = T_cam2base[:3, :3].T @ np.array([0.0, 0.0, -1.0])

            try:
                if args.estimator == "anygrasp":
                    est_res = est_mod.infer_frame(
                        net,
                        snap_color,
                        snap_depth,
                        K,
                        cfg=anygrasp_cfg,
                        min_depth=min_depth,
                        max_depth=max_depth,
                        yolo_model=yolo_model,
                        yolo_opts=yolo_opts,
                        target_class=target_label,
                        target_margin_px=target_margin_px,
                        target_expand_ratio=target_expand_ratio,
                        max_grasp_width_m=GRIPPER_MAX_DISTANCE_M,
                        preferred_approach_cam=preferred_approach_cam,
                        build_o3d=False,
                    )
                else:
                    est_res = est_mod.infer_frame(
                        net,
                        snap_color,
                        snap_depth,
                        K,
                        num_point=int(graspnet_cfg.get("num_point", 20000)),
                        min_depth=min_depth,
                        max_depth=max_depth,
                        collision_thresh=float(graspnet_cfg.get("collision_thresh", 0.01)),
                        voxel_size=0.005,
                        yolo_model=yolo_model,
                        yolo_opts=yolo_opts,
                        target_class=target_label,
                        target_margin_px=target_margin_px,
                        target_expand_ratio=target_expand_ratio,
                        max_grasp_width_m=GRIPPER_MAX_DISTANCE_M,
                        build_o3d=False,
                    )
            except Exception as exc:
                status = f"{args.estimator} failed: {exc}"
                print(f"[G] {status}")
                continue

            if T_cam2base is None:
                print("[G] Hand-eye calibration unavailable; cannot plan robot pose.")
                continue

            # 4) Respect VLM grasp strategy (`upright_side_grasp` vs `top_down` AnyGrasp)
            selected_exec = None
            chosen_label = args.estimator
            if p.grasp_strategy == "upright_side_grasp" and selected_det is not None:
                selected_exec = plan_upright_cylinder_grasp(
                    robot.ik_checker,
                    est_res.raw_cloud,
                    selected_det,
                    K,
                    T_cam2base,
                    snap_color.shape[:2],
                    pregrasp_offset_m=pre_off,
                    retreat_offset_m=ret_off,
                    min_base_z_m=min_z,
                    max_gripper_width_m=GRIPPER_MAX_DISTANCE_M,
                    safety_cfg=anygrasp_safety,
                    side_cfg=cfg.get("grasp_pipeline", {}).get("upright_side_grasp", {}),
                )
                if selected_exec is not None:
                    chosen_label = "SideCup"

            if selected_exec is None and est_res.best is not None:
                selected_exec = _select_executable_grasp(
                    robot.ik_checker,
                    est_res.grasps,
                    T_cam2base,
                    pre_off,
                    ret_off,
                    ins_depth,
                    min_z,
                    anygrasp_safety=anygrasp_safety if args.estimator == "anygrasp" else None,
                    already_nms=est_res.already_nms,
                    max_ik_candidates=max_ik,
                )
            if selected_exec is None:
                status = f"No IK-reachable grasp above z={min_z:.3f}m"
                print(f"[G] {status}")
                continue

            best, grasp6d, pre6d, retreat6d = selected_exec
            frozen = True
            snap_disp = draw_detections_overlay(snap_color, snap_dets, selected_det, target_label)
            draw_best_grasp_projection(snap_disp, best, K)
            snap_disp = draw_status(
                snap_disp,
                f"SNAPSHOT [{chosen_label}] | preset={p.preset_name} F={p.target_force:.0f} ({p.grasp_strategy})",
                f"VLM: {a.target_name} ({a.material}, frag={a.fragility_score}/5)",
                frozen=True,
                title=window_name,
            )
            last_display = snap_disp
            cv2.imshow(window_name, snap_disp)
            cv2.waitKey(1)

            # 5) Apply VLM-synthesized tactile GraspConfig, GraspPrior, TestLiftConfig & gravity-FF onto live driver
            pipeline.apply_to_grasp_driver(robot.grasp_driver, plan_res, policy_cfg=vlm_cfg.policy)

            # 6) Execute grasp + 2 cm test-lift + retreat
            prev_grasp_res = getattr(robot.grasp_driver, "last_grasp_result", None)
            seq_ok = execute_grasp_sequence(
                robot.controller,
                robot.grasp_driver,
                grasp6d,
                pre6d,
                retreat6d,
                robot.ready_cfg,
                motion_cfg=motion_cfg,
                dry_run=args.dry_run,
                confirm_motion=args.confirm_motion,
                arm=robot.arm,
                n_joints=robot.n_joints,
            )

            # 7) Close the learning loop: store real tactile stiffness, test-lift & transport slip outcome in memory
            if not args.dry_run:
                cur_grasp_res = getattr(robot.grasp_driver, "last_grasp_result", None)
                if cur_grasp_res is not None and cur_grasp_res is not prev_grasp_res:
                    ctrl = getattr(robot.grasp_driver, "_controller", None)
                    latest_rd = getattr(robot.grasp_driver, "latest_tactile_reading", None)
                    still_holding = bool(robot.grasp_driver.is_holding()) if seq_ok else False
                    payload_est = getattr(robot.grasp_driver, "last_payload_estimate", None)
                    measured_w = (
                        float(payload_est.estimated_weight_n)
                        if payload_est is not None and getattr(payload_est, "valid", False)
                        else None
                    )
                    entry = pipeline.record_execution_outcome(
                        plan_res,
                        cur_grasp_res,
                        getattr(robot.grasp_driver, "last_test_lift_result", None),
                        sequence_success=bool(seq_ok and still_holding),
                        transport_slip_recoveries=int(getattr(ctrl, "slip_recoveries", 0)) if ctrl is not None else 0,
                        transport_slip_escalations=int(getattr(ctrl, "slip_escalations", 0)) if ctrl is not None else 0,
                        final_preset_override=(
                            getattr(getattr(ctrl, "config", None), "preset_name", None) if ctrl is not None else None
                        ),
                        final_force_override=float(latest_rd.total_force) if latest_rd is not None else None,
                        final_peak_taxel_override=float(latest_rd.peak_taxel) if latest_rd is not None else None,
                        final_force_n_override=latest_rd.total_force_n if latest_rd is not None else None,
                        measured_weight_n=measured_w,
                    )
                    if entry is not None:
                        print(
                            f"[Memory] Recorded '{entry.target_name}': {entry.initial_preset} -> {entry.final_preset} "
                            f"(ok={entry.success}, F={entry.final_force:.0f}, stiff={entry.measured_stiffness_class}, "
                            f"slipped={entry.slipped}, esc={entry.escalations})"
                        )
    finally:
        robot.close()
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
