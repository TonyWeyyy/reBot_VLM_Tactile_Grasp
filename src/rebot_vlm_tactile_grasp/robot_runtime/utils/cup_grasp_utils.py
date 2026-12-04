"""Dedicated oblique side-body grasp planner for upright hollow cups/cylinders.

Why this exists:
  For an upright hollow paper cup (e.g. 8 cm rim diameter) viewed from above with
  a 90 mm parallel gripper, top-down AnyGrasp frequently selects thin-wall rim
  pinches (1 finger inside, 1 finger outside) or tilted edge grasps that tip the
  lightweight cup over.

  Instead, when an upright cup-like target is detected, this module estimates its
  true 3D cylinder axis (compensating for single-view front-shell depth bias) and
  plans a clean radial oblique side-body grasp:
    - Parallel soft fingers open horizontally (+Y) to straddle the tapered cup body
      (~65-72 mm mid-height width, well inside the 90 mm jaw opening).
    - Pregrasp backs off along -tool_X clear of the cup front wall & rim.
    - Retreat lifts vertically straight UP (+Z_base) so the cup never drags.
    - Automatically sweeps oblique pitches [0.35, 0.50, 0.65, 0.80] rad and picks
      the shallowest pose passing workspace safety and chained Pinocchio IK.
    - Automatically returns None (falling back to AnyGrasp) if the cup is lying
      flat on its side, too wide for the gripper, or IK-unreachable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from rebot_vlm_tactile_grasp.robot_runtime.utils.pointcloud import bbox_region_mask, mask_region_mask
from rebot_vlm_tactile_grasp.robot_runtime.utils.transforms import pose6d_to_mat4
from rebot_vlm_tactile_grasp.robot_runtime.utils.yolo_utils import YoloDetection


DEFAULT_UPRIGHT_SIDE_GRASP_CLASSES = (
    "cup",
    "paper cup",
    "coffee cup",
    "light blue coffee cup",
    "mug",
)


@dataclass
class SyntheticGrasp:
    """AnyGrasp-compatible grasp container for visualization & logging."""

    translation: np.ndarray
    rotation_matrix: np.ndarray
    width: float
    height: float = 0.03
    depth: float = 0.02
    score: float = 1.0


def should_use_upright_side_grasp(
    target_label: Optional[str],
    cfg: dict[str, Any],
) -> bool:
    """Return True if ``target_label`` matches configured upright side-grasp classes."""
    if not target_label:
        return False
    gp = cfg.get("grasp_pipeline") if isinstance(cfg, dict) else None
    scfg = gp.get("upright_side_grasp") if isinstance(gp, dict) else None
    if isinstance(scfg, dict) and not bool(scfg.get("enabled", True)):
        return False
    classes = (
        scfg.get("classes", DEFAULT_UPRIGHT_SIDE_GRASP_CLASSES)
        if isinstance(scfg, dict)
        else DEFAULT_UPRIGHT_SIDE_GRASP_CLASSES
    )
    label_norm = str(target_label).strip().lower()
    for item in classes or ():
        item_norm = str(item).strip().lower()
        if item_norm and (label_norm == item_norm or item_norm in label_norm):
            return True
    return False


def _pose_in_workspace(
    pose6d: tuple[float, ...],
    lower: np.ndarray,
    upper: np.ndarray,
    min_z: float,
) -> bool:
    xyz = np.asarray(pose6d[:3], dtype=np.float64)
    if not np.isfinite(xyz).all():
        return False
    if float(xyz[2]) < float(min_z):
        return False
    return bool(np.all(xyz >= lower) and np.all(xyz <= upper))


def _check_chain_ik(ik_checker: Any, poses: Sequence[tuple[float, ...]]) -> bool:
    if hasattr(ik_checker, "check_chain"):
        ok, _, _ = ik_checker.check_chain(poses)
        return bool(ok)
    for pose in poses:
        ok, _ = ik_checker.check(*pose)
        if not ok:
            return False
    return True


def plan_upright_cylinder_grasp(
    ik_checker: Any,
    points_cam: np.ndarray,
    target: Optional[YoloDetection],
    K: np.ndarray,
    T_cam2base: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pregrasp_offset_m: float = 0.09,
    retreat_offset_m: float = 0.10,
    min_base_z_m: float = 0.01,
    max_gripper_width_m: float = 0.09,
    safety_cfg: Optional[dict[str, Any]] = None,
    side_cfg: Optional[dict[str, Any]] = None,
) -> Optional[tuple[SyntheticGrasp, tuple[float, ...], tuple[float, ...], tuple[float, ...]]]:
    """Plan an IK-verified radial oblique side-body grasp for an upright cup/cylinder."""
    if target is None or points_cam is None or len(points_cam) < 30:
        return None

    scfg = dict(side_cfg or {})
    safety = dict(safety_cfg or {})

    # 1. Extract tight 3D points belonging strictly to the target cup (no dilation -> avoids tabletop bleed)
    pts_cam = np.asarray(points_cam, dtype=np.float64)
    if target.mask is not None and np.any(target.mask > 0):
        sel = mask_region_mask(pts_cam, target.mask, K, dilate_px=0, image_shape=image_shape)
    else:
        sel = bbox_region_mask(
            pts_cam,
            target.bbox_xyxy,
            K,
            margin_px=0,
            expand_ratio=1.0,
            image_shape=image_shape,
        )
    if int(sel.sum()) < int(scfg.get("min_points", 40)):
        return None

    T = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = (T[:3, :3] @ pts_cam[sel].T).T + T[:3, 3]
    finite = np.isfinite(pts_base).all(axis=1)
    pts_base = pts_base[finite]
    if len(pts_base) < int(scfg.get("min_points", 40)):
        return None

    # Remove points below tabletop floor
    table_floor_z = float(scfg.get("table_floor_z_m", -0.01))
    pts_base = pts_base[pts_base[:, 2] >= table_floor_z]
    if len(pts_base) < 30:
        return None

    # 2. Check that the object is genuinely upright (not lying flat on its side)
    z_vals = pts_base[:, 2]
    z_lo = max(0.0, float(np.percentile(z_vals, 5)))
    z_hi = float(np.percentile(z_vals, 98))
    cup_height = z_hi - z_lo
    min_upright_h = float(scfg.get("min_upright_height_m", 0.055))
    if cup_height < min_upright_h:
        print(
            f"[SideCup] Target height={cup_height * 100:.1f}cm < {min_upright_h * 100:.1f}cm "
            "(looks flat/non-upright); falling back to AnyGrasp."
        )
        return None

    # 3. Slice middle body to measure true outer width and compensate single-view front-shell bias
    mid_lo = z_lo + float(scfg.get("mid_slice_low_ratio", 0.25)) * cup_height
    mid_hi = z_lo + float(scfg.get("mid_slice_high_ratio", 0.78)) * cup_height
    mid_pts = pts_base[(pts_base[:, 2] >= mid_lo) & (pts_base[:, 2] <= mid_hi)]
    if len(mid_pts) < 20:
        mid_pts = pts_base

    med_xy = np.median(mid_pts[:, :2], axis=0)
    med_norm = float(np.hypot(med_xy[0], med_xy[1]))
    if med_norm < 1e-4:
        return None
    u_rad = med_xy / med_norm
    u_lat = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)

    rad_proj = mid_pts[:, :2] @ u_rad
    lat_proj = mid_pts[:, :2] @ u_lat

    lat_lo = float(np.percentile(lat_proj, 5))
    lat_hi = float(np.percentile(lat_proj, 95))
    mid_width = lat_hi - lat_lo
    width_margin = float(safety.get("width_margin_m", 0.003))
    max_safe_width = float(max_gripper_width_m) - width_margin
    if mid_width > max_safe_width:
        print(
            f"[SideCup] Measured mid-body width={mid_width * 100:.1f}cm > "
            f"safe jaw limit={max_safe_width * 100:.1f}cm; falling back to AnyGrasp."
        )
        return None

    min_r = float(scfg.get("min_radius_m", 0.022))
    max_r = float(scfg.get("max_radius_m", 0.044))
    est_radius = float(np.clip(0.5 * mid_width, min_r, max_r))

    # Front surface of cylinder + estimated radius = true geometric cylinder axis.
    # Use p3 (not p10) because a hollow cup's interior back wall skews higher percentiles deeper.
    r_front = float(np.percentile(rad_proj, 3))
    r_back = float(np.percentile(rad_proj, 97))
    radial_bias = float(scfg.get("radial_bias_m", 0.0))
    r_center = r_front + est_radius + radial_bias
    lat_center = 0.5 * (lat_lo + lat_hi)

    center_xy = r_center * u_rad + lat_center * u_lat
    cx, cy = float(center_xy[0]), float(center_xy[1])

    grasp_h_ratio = float(scfg.get("grasp_height_ratio", 0.52))
    min_grasp_z = float(scfg.get("min_grasp_z_m", max(min_base_z_m + 0.032, 0.042)))
    cz = max(min_grasp_z, z_lo + grasp_h_ratio * cup_height)

    # Exact CAD offset of the SEN0705 4x8 tactile pad center ahead of URDF `gripper_end` (+1.71 cm along tool +X).
    # Backing TCP off by sensor_pad_offset_m along -tool_X places the 4x8 sensor pad (not the finger root!) on (cx, cy, cz).
    sensor_pad_offset = float(scfg.get("sensor_pad_offset_m", 0.0171))

    # 4. Sweep oblique pitches from shallowest (most side-hugging) to steepest until IK chain succeeds
    yaw = float(np.arctan2(cy, cx))
    pitch_candidates = [
        float(p) for p in scfg.get("pitch_candidates_rad", (0.35, 0.50, 0.65, 0.80))
    ]
    pre_off = float(scfg.get("pregrasp_offset_m", max(pregrasp_offset_m, 0.085)))
    ret_off = float(scfg.get("retreat_offset_m", max(retreat_offset_m, 0.095)))

    lower = np.asarray(safety.get("base_workspace_min", [0.10, -0.25, 0.01]), dtype=np.float64)
    upper = np.asarray(safety.get("base_workspace_max", [0.60, 0.25, 0.45]), dtype=np.float64)

    for pitch in pitch_candidates:
        # Tool +X approach direction at (roll=0, pitch, yaw)
        ax = float(np.cos(yaw) * np.cos(pitch))
        ay = float(np.sin(yaw) * np.cos(pitch))
        az = float(-np.sin(pitch))

        tcp_x = cx - sensor_pad_offset * ax
        tcp_y = cy - sensor_pad_offset * ay
        tcp_z = cz - sensor_pad_offset * az

        grasp6d = (tcp_x, tcp_y, tcp_z, 0.0, pitch, yaw)
        pre6d = (
            tcp_x - pre_off * ax,
            tcp_y - pre_off * ay,
            tcp_z - pre_off * az,
            0.0,
            pitch,
            yaw,
        )
        # Lift strictly vertically UP so the upright cup never drags across the table!
        retreat6d = (tcp_x, tcp_y, tcp_z + ret_off, 0.0, pitch, yaw)

        if not (
            _pose_in_workspace(pre6d, lower, upper, min_base_z_m)
            and _pose_in_workspace(grasp6d, lower, upper, min_base_z_m)
            and _pose_in_workspace(retreat6d, lower, upper, min_base_z_m)
        ):
            continue

        if not _check_chain_ik(ik_checker, (pre6d, grasp6d, retreat6d)):
            continue

        # Convert base grasp back to camera frame for visualization crosshair & logging
        T_grasp_base = pose6d_to_mat4(*grasp6d)
        T_grasp_cam = np.linalg.inv(T) @ T_grasp_base
        synth = SyntheticGrasp(
            translation=T_grasp_cam[:3, 3].astype(np.float64),
            rotation_matrix=T_grasp_cam[:3, :3].astype(np.float64),
            width=float(np.clip(mid_width, 0.02, max_safe_width)),
            height=0.03,
            depth=0.02,
            score=1.0,
        )
        print(
            f"[SideCup] Upright cup detected: height={cup_height * 100:.1f}cm, "
            f"mid_width={mid_width * 100:.1f}cm, r_front={r_front:.3f}m, r_back={r_back:.3f}m, "
            f"pad_target=({cx:+.3f},{cy:+.3f},{cz:+.3f}), tcp=({tcp_x:+.3f},{tcp_y:+.3f},{tcp_z:+.3f}), "
            f"pitch={np.rad2deg(pitch):.1f}deg, yaw={np.rad2deg(yaw):.1f}deg -> IK chain OK"
        )
        return synth, grasp6d, pre6d, retreat6d

    print("[SideCup] No oblique side-grasp passed workspace+IK; falling back to AnyGrasp.")
    return None
