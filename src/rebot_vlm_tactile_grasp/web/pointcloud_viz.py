"""Pure NumPy + OpenCV 3D Point Cloud & AnyGrasp/SideCup Candidate Gripper renderer.

Reproduces `rebot_grasp`'s classic Open3D AnyGrasp look (RGB-colored 3D point cloud +
score-colored Top-K 3D parallel-jaw grippers) completely headless with zero X11/Open3D
window crashes, ready for live MJPEG streaming at 8-10 fps in the Web Console.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np


def build_colored_cloud_from_rgbd(
    color_bgr: Optional[np.ndarray],
    depth_mm: Optional[np.ndarray],
    K: Optional[np.ndarray],
    *,
    min_depth_m: float = 0.08,
    max_depth_m: float = 1.15,
    stride: int = 4,
    max_points: int = 16000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project aligned RGB-D frame into `(points_cam [N,3], colors_bgr [N,3])`."""
    if depth_mm is None or K is None or depth_mm.ndim != 2:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    step = max(1, int(stride))
    d_sub = depth_mm[::step, ::step].astype(np.float32) / 1000.0
    valid = np.isfinite(d_sub) & (d_sub > float(min_depth_m)) & (d_sub < float(max_depth_m))
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    vs, us = np.nonzero(valid)
    u_full = (us * step).astype(np.float32)
    v_full = (vs * step).astype(np.float32)
    z = d_sub[vs, us]

    fx = float(K[0, 0]) if float(K[0, 0]) > 1e-3 else 600.0
    fy = float(K[1, 1]) if float(K[1, 1]) > 1e-3 else 600.0
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u_full - cx) * z / fx
    y = (v_full - cy) * z / fy
    pts = np.stack([x, y, z], axis=-1).astype(np.float32)

    if color_bgr is not None and color_bgr.shape[:2] == depth_mm.shape[:2]:
        cols = color_bgr[vs * step, us * step, :3].astype(np.uint8)
    else:
        cols = _height_colors_bgr(pts[:, 2])

    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        pts = pts[idx]
        cols = cols[idx]
    return pts, cols


def sample_colors_for_cloud(
    points_cam: np.ndarray,
    color_bgr: Optional[np.ndarray],
    K: Optional[np.ndarray],
) -> np.ndarray:
    """Sample BGR colors from `color_bgr` for an arbitrary `points_cam [N,3]` cloud."""
    pts = np.asarray(points_cam, dtype=np.float32)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    if color_bgr is None or K is None or color_bgr.ndim != 3:
        return _height_colors_bgr(pts[:, 2])

    h, w = color_bgr.shape[:2]
    z = np.maximum(pts[:, 2], 1e-4)
    u = np.round(pts[:, 0] * float(K[0, 0]) / z + float(K[0, 2])).astype(np.int32)
    v = np.round(pts[:, 1] * float(K[1, 1]) / z + float(K[1, 2])).astype(np.int32)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    cols = _height_colors_bgr(pts[:, 2])
    if np.any(inside):
        cols[inside] = color_bgr[v[inside], u[inside], :3]
    return cols


def _height_colors_bgr(z_vals: np.ndarray) -> np.ndarray:
    if z_vals.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    z_lo = float(np.percentile(z_vals, 5))
    z_hi = float(np.percentile(z_vals, 95))
    norm = np.clip((z_vals - z_lo) / max(1e-3, z_hi - z_lo), 0.0, 1.0)
    gray = ((1.0 - norm) * 255.0).astype(np.uint8).reshape(-1, 1)
    cmap_code = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(gray, cmap_code).reshape(-1, 3)


def _score_to_bgr(norm_score: float) -> Tuple[int, int, int]:
    """Classic graspnetAPI/Open3D-inspired score color (low=blue/cyan -> mid=amber -> high=bright red)."""
    s = float(np.clip(norm_score, 0.0, 1.0))
    if s < 0.5:
        t = s * 2.0
        # Blue-cyan (235, 190, 60) -> Yellow-orange (40, 210, 250)
        b = int(round(235 * (1 - t) + 40 * t))
        g = int(round(190 * (1 - t) + 210 * t))
        r = int(round(60 * (1 - t) + 250 * t))
    else:
        t = (s - 0.5) * 2.0
        # Yellow-orange (40, 210, 250) -> Vivid Red (40, 55, 255)
        b = 40
        g = int(round(210 * (1 - t) + 55 * t))
        r = 255
    return (b, g, r)


def _grasp_fork_segments_cam(grasp: Any) -> list[Tuple[np.ndarray, np.ndarray]]:
    """Build 4 line segments describing a classic AnyGrasp/graspnetAPI parallel-jaw gripper fork."""
    t = np.asarray(getattr(grasp, "translation", [0.0, 0.0, 0.5]), dtype=np.float64).reshape(3)
    R = np.asarray(getattr(grasp, "rotation_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    width = float(np.clip(getattr(grasp, "width", 0.06), 0.015, 0.11))
    depth = float(np.clip(getattr(grasp, "depth", 0.025), 0.015, 0.055))
    half_w = 0.5 * width
    palm_x = -0.018
    tail_len = 0.048

    # AnyGrasp / graspnetAPI convention: +X approach, +Y closing axis
    local_pts = {
        "tip_l": np.array([depth, +half_w, 0.0]),
        "tip_r": np.array([depth, -half_w, 0.0]),
        "base_l": np.array([palm_x, +half_w, 0.0]),
        "base_r": np.array([palm_x, -half_w, 0.0]),
        "neck": np.array([palm_x, 0.0, 0.0]),
        "wrist": np.array([palm_x - tail_len, 0.0, 0.0]),
    }
    world = {k: (R @ p + t) for k, p in local_pts.items()}
    return [
        (world["tip_l"], world["base_l"]),
        (world["tip_r"], world["base_r"]),
        (world["base_l"], world["base_r"]),
        (world["neck"], world["wrist"]),
    ]


def _extract_candidate_grasps(grasps: Any, max_count: int = 20) -> List[Any]:
    if grasps is None:
        return []
    out: List[Any] = []
    try:
        n = min(int(len(grasps)), int(max_count))
        for i in range(n):
            out.append(grasps[i])
    except Exception:
        pass
    return out


def render_pointcloud_grasp_canvas(
    points_cam: np.ndarray,
    colors_bgr: Optional[np.ndarray] = None,
    *,
    best_grasp: Any = None,
    candidate_grasps: Any = None,
    place_center_cam: Optional[np.ndarray] = None,
    planner_name: str = "Live AnyGrasp",
    target_name: str = "",
    view_yaw_deg: float = -24.0,
    view_pitch_deg: float = 22.0,
    width_px: int = 860,
    height_px: int = 440,
) -> np.ndarray:
    """Render a live dual-view (3D Perspective + Top-Down BEV) point cloud + score-colored grippers."""
    canvas = np.full((height_px, width_px, 3), (14, 19, 29), dtype=np.uint8)
    header_h = 36
    cv2.rectangle(canvas, (0, 0), (width_px, header_h), (22, 29, 44), -1)

    pts = np.asarray(points_cam, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 10:
        cv2.putText(
            canvas,
            f"3D POINT CLOUD ({planner_name}) - Waiting for depth cloud...",
            (16, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (205, 218, 238),
            1,
            cv2.LINE_AA,
        )
        return canvas

    max_render = 14000
    cols = (
        np.asarray(colors_bgr, dtype=np.uint8)
        if (colors_bgr is not None and len(colors_bgr) == len(pts))
        else _height_colors_bgr(pts[:, 2])
    )
    if len(pts) > max_render:
        idx = np.linspace(0, len(pts) - 1, max_render, dtype=np.int64)
        pts = pts[idx]
        cols = cols[idx]

    cands = _extract_candidate_grasps(candidate_grasps, max_count=20)
    if best_grasp is None and cands:
        best_grasp = cands[0]

    # Center viewport cleanly around best grasp or scene median
    if best_grasp is not None and hasattr(best_grasp, "translation"):
        center = np.asarray(best_grasp.translation, dtype=np.float32).reshape(3)
    else:
        center = np.median(pts, axis=0).astype(np.float32)

    rel = pts - center
    dist = np.linalg.norm(rel, axis=1)
    keep = dist < 0.52
    if int(keep.sum()) >= 50:
        pts_v = pts[keep]
        cols_v = cols[keep]
        rel_v = rel[keep]
    else:
        pts_v, cols_v, rel_v = pts, cols, rel

    span = max(0.18, float(np.percentile(np.linalg.norm(rel_v, axis=1), 92)) * 1.38)

    split_x = int(width_px * 0.62)
    cv2.line(canvas, (split_x, header_h), (split_x, height_px), (42, 54, 76), 1)

    # ---- Left Pane: 3D Perspective View (Open3D-like orbit camera) ----
    l_w = split_x - 8
    l_h = height_px - header_h - 8
    l_cx = split_x // 2
    l_cy = header_h + l_h // 2 + 6

    yaw = math.radians(float(view_yaw_deg))
    pitch = math.radians(float(view_pitch_deg))
    cy_a, sy_a = math.cos(yaw), math.sin(yaw)
    cp_a, sp_a = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy_a, 0.0, sy_a], [0.0, 1.0, 0.0], [-sy_a, 0.0, cy_a]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp_a, -sp_a], [0.0, sp_a, cp_a]], dtype=np.float32)
    R_view = Rx @ Ry
    cam_dist = span * 2.35
    focal_3d = min(l_w, l_h) * 1.22

    def _proj_3d(p_cam: np.ndarray) -> Tuple[int, int, float]:
        p_rot = R_view @ (p_cam.astype(np.float32) - center)
        zv = float(p_rot[2]) + cam_dist
        if zv < 0.05:
            zv = 0.05
        u = int(round(l_cx + float(p_rot[0]) * focal_3d / zv))
        v = int(round(l_cy + float(p_rot[1]) * focal_3d / zv))
        return u, v, zv

    p_rot_all = (R_view @ rel_v.T).T
    zv_all = p_rot_all[:, 2] + cam_dist
    order = np.argsort(-zv_all)
    zv_s = np.maximum(zv_all[order], 0.05)
    u_3d = np.round(l_cx + p_rot_all[order, 0] * focal_3d / zv_s).astype(np.int32)
    v_3d = np.round(l_cy + p_rot_all[order, 1] * focal_3d / zv_s).astype(np.int32)
    c_3d = cols_v[order]

    in_l = (u_3d >= 2) & (u_3d < split_x - 3) & (v_3d >= header_h + 2) & (v_3d < height_px - 3)
    u_ok, v_ok, c_ok = u_3d[in_l], v_3d[in_l], c_3d[in_l]
    # 2x2 splat for rich, solid Open3D-like point cloud appearance
    canvas[v_ok, u_ok] = c_ok
    canvas[v_ok, u_ok + 1] = c_ok
    canvas[v_ok + 1, u_ok] = c_ok

    # Subtle 3D origin axes
    axis_len = span * 0.22
    o_u, o_v, _ = _proj_3d(center)
    for vec, col in (
        (np.array([axis_len, 0, 0]), (70, 90, 255)),
        (np.array([0, axis_len, 0]), (70, 230, 90)),
        (np.array([0, 0, axis_len]), (255, 165, 60)),
    ):
        eu, ev, _ = _proj_3d(center + vec)
        if 0 <= o_u < split_x and 0 <= eu < split_x:
            cv2.line(canvas, (o_u, o_v), (eu, ev), col, 1, cv2.LINE_AA)

    # ---- Right Pane: Top-Down XY Bird's-Eye View ----
    r_x0 = split_x + 4
    r_w = width_px - r_x0 - 4
    r_h = height_px - header_h - 8
    r_cx = r_x0 + r_w // 2
    r_cy = header_h + r_h // 2 + 6
    scale_bev = min(r_w, r_h) / max(0.24, span * 2.05)

    step_px = max(12, int(round(0.05 * scale_bev)))
    for gx in range(r_cx % step_px + r_x0, width_px - 2, step_px):
        cv2.line(canvas, (gx, header_h + 2), (gx, height_px - 2), (24, 32, 46), 1)
    for gy in range(header_h + 2 + ((r_cy - header_h) % step_px), height_px - 2, step_px):
        cv2.line(canvas, (r_x0, gy), (width_px - 2, gy), (24, 32, 46), 1)

    def _proj_bev(p_cam: np.ndarray) -> Tuple[int, int]:
        d = p_cam.astype(np.float32) - center
        u = int(round(r_cx + float(d[0]) * scale_bev))
        v = int(round(r_cy + float(d[1]) * scale_bev))
        return u, v

    u_bev = np.round(r_cx + rel_v[order, 0] * scale_bev).astype(np.int32)
    v_bev = np.round(r_cy + rel_v[order, 1] * scale_bev).astype(np.int32)
    in_r = (u_bev >= r_x0) & (u_bev < width_px - 3) & (v_bev >= header_h + 2) & (v_bev < height_px - 3)
    ub_ok, vb_ok, cb_ok = u_bev[in_r], v_bev[in_r], c_3d[in_r]
    canvas[vb_ok, ub_ok] = cb_ok
    canvas[vb_ok, ub_ok + 1] = cb_ok

    # ---- Draw Top-K Score-Colored AnyGrasp Candidate Grippers (lowest -> highest) ----
    if cands:
        scores = [float(getattr(g, "score", 0.5)) for g in cands]
        s_min, s_max = min(scores), max(scores)
        s_rng = max(1e-4, s_max - s_min)
        # Draw lower-score grippers first so high-score grippers sit cleanly on top
        for rank_idx in range(len(cands) - 1, -1, -1):
            cg = cands[rank_idx]
            norm_s = (scores[rank_idx] - s_min) / s_rng if len(cands) > 1 else 1.0
            col = _score_to_bgr(norm_s)
            thick = 2 if rank_idx < 5 else 1
            segs = _grasp_fork_segments_cam(cg)
            for p1, p2 in segs:
                u1, v1, _ = _proj_3d(p1)
                u2, v2, _ = _proj_3d(p2)
                if 2 <= u1 < split_x - 2 and 2 <= u2 < split_x - 2 and header_h < v1 < height_px and header_h < v2 < height_px:
                    cv2.line(canvas, (u1, v1), (u2, v2), col, thick, cv2.LINE_AA)
                bu1, bv1 = _proj_bev(p1)
                bu2, bv2 = _proj_bev(p2)
                if r_x0 <= bu1 < width_px - 2 and r_x0 <= bu2 < width_px - 2 and header_h < bv1 < height_px and header_h < bv2 < height_px:
                    cv2.line(canvas, (bu1, bv1), (bu2, bv2), col, thick, cv2.LINE_AA)

    # ---- Highlight Selected / Rank #1 Optimal 6-DoF Grasp Fork (Bright Neon Green) ----
    score_txt = ""
    if best_grasp is not None:
        segs = _grasp_fork_segments_cam(best_grasp)
        for idx_s, (p1, p2) in enumerate(segs):
            col = (70, 255, 110) if idx_s < 3 else (60, 235, 255)
            u1, v1, _ = _proj_3d(p1)
            u2, v2, _ = _proj_3d(p2)
            if 2 <= u1 < split_x - 2 and 2 <= u2 < split_x - 2:
                cv2.line(canvas, (u1, v1), (u2, v2), (10, 30, 15), 5, cv2.LINE_AA)
                cv2.line(canvas, (u1, v1), (u2, v2), col, 3, cv2.LINE_AA)
            bu1, bv1 = _proj_bev(p1)
            bu2, bv2 = _proj_bev(p2)
            if r_x0 <= bu1 < width_px - 2 and r_x0 <= bu2 < width_px - 2:
                cv2.line(canvas, (bu1, bv1), (bu2, bv2), (10, 30, 15), 5, cv2.LINE_AA)
                cv2.line(canvas, (bu1, bv1), (bu2, bv2), col, 3, cv2.LINE_AA)
        sc = float(getattr(best_grasp, "score", 0.0))
        gw_mm = float(getattr(best_grasp, "width", 0.0)) * 1000.0
        score_txt = f"  |  Best:{sc:.2f}  W:{gw_mm:.0f}mm  Grippers:{len(cands)}"
    elif cands:
        score_txt = f"  |  Grippers:{len(cands)}"

    # ---- Optional 3D Place Target Marker ----
    if place_center_cam is not None:
        pc = np.asarray(place_center_cam, dtype=np.float32).reshape(3)
        pu, pv, _ = _proj_3d(pc)
        if 4 <= pu < split_x - 4 and header_h + 4 <= pv < height_px - 4:
            cv2.drawMarker(canvas, (pu, pv), (40, 200, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
            cv2.putText(canvas, "PLACE", (pu + 8, pv - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 200, 255), 1, cv2.LINE_AA)
        bpu, bpv = _proj_bev(pc)
        if r_x0 + 4 <= bpu < width_px - 4 and header_h + 4 <= bpv < height_px - 4:
            cv2.drawMarker(canvas, (bpu, bpv), (40, 200, 255), cv2.MARKER_TILTED_CROSS, 18, 2)

    tgt_tag = f" [{target_name}]" if target_name else ""
    cv2.putText(
        canvas,
        f"LIVE 3D POINT CLOUD · {planner_name}{tgt_tag}  |  Pts:{len(pts_v)}{score_txt}",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (232, 242, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"3D View (yaw={view_yaw_deg:.0f} deg, pitch={view_pitch_deg:.0f} deg)  |  Red=High Score  Green=Selected",
        (12, height_px - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (155, 175, 205),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Top-Down BEV (5cm grid)",
        (r_x0 + 8, height_px - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (155, 175, 205),
        1,
        cv2.LINE_AA,
    )
    return canvas
