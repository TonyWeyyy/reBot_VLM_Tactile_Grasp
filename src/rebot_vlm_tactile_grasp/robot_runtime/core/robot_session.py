"""Unified robot session lifecycle, motion settling, and pick/place execution."""

from __future__ import annotations

import inspect
import time
from typing import Any, Optional

import numpy as np

from rebot_vlm_tactile_grasp.gravity_feedforward import (
    ArmGravityPayloadEstimator,
    GravityFeedforwardConfig,
)
from rebot_vlm_tactile_grasp.robot_runtime.core.ik_planner import IkChecker


def wait_motion(
    controller: Any,
    duration: float,
    extra: float = 0.6,
    *,
    arm: Any = None,
    n_joints: Optional[int] = None,
    settle_tol: Optional[float] = 0.03,
    settle_timeout: float = 1.0,
) -> bool:
    """Wait for trajectory send thread to finish, plus optional joint settling check."""
    thread = getattr(controller, "_send_thread", None)
    if thread is not None and thread.is_alive():
        thread.join(timeout=float(duration) + float(extra) + 2.0)
    else:
        time.sleep(max(0.0, float(duration) + float(extra)))

    if arm is None or settle_tol is None:
        return True

    q_target = getattr(controller, "_q_target", None)
    if q_target is None:
        return True
    n = int(n_joints) if n_joints is not None else len(q_target)
    deadline = time.monotonic() + max(0.0, float(settle_timeout))
    while True:
        try:
            q_now = np.asarray(arm.get_state(request_feedback=False)[0][:n], dtype=np.float64)
            if float(np.max(np.abs(q_now - np.asarray(q_target[:n], dtype=np.float64)))) <= float(settle_tol):
                return True
        except Exception:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def move_ready(
    controller: Any,
    ready_cfg: dict[str, Any],
    *,
    duration_override: Optional[float] = None,
    arm: Any = None,
    n_joints: Optional[int] = None,
) -> bool:
    duration = float(duration_override if duration_override is not None else ready_cfg.get("duration", 3.0))
    ok = controller.move_to_traj(
        x=float(ready_cfg.get("x", 0.25)),
        y=float(ready_cfg.get("y", 0.0)),
        z=float(ready_cfg.get("z", 0.35)),
        roll=float(ready_cfg.get("roll", 0.0)),
        pitch=float(ready_cfg.get("pitch", 1.2)),
        yaw=float(ready_cfg.get("yaw", 0.0)),
        duration=duration,
    )
    if ok:
        wait_motion(controller, duration, arm=arm, n_joints=n_joints)
    return bool(ok)


def _confirm(expected: str, prompt: str, enabled: bool) -> bool:
    if not enabled:
        return True
    return input(prompt).strip() == expected


def _gripper_still_holding(grasp_driver: Any) -> bool:
    if hasattr(grasp_driver, "is_holding"):
        return bool(grasp_driver.is_holding())
    return True


def _call_driver_grasp(grasp_driver: Any) -> bool:
    """Invoke `grasp_driver.grasp(prior=...)` when supported, consuming `_pending_grasp_prior` once."""
    prior = getattr(grasp_driver, "_pending_grasp_prior", None)
    if hasattr(grasp_driver, "_pending_grasp_prior"):
        setattr(grasp_driver, "_pending_grasp_prior", None)
    if prior is not None:
        try:
            sig = inspect.signature(grasp_driver.grasp)
            if "prior" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return bool(grasp_driver.grasp(prior=prior))
        except (TypeError, ValueError):
            pass
    return bool(grasp_driver.grasp())


def _log_tactile_grasp_result(prefix: str, grasp_driver: Any) -> None:
    res = getattr(grasp_driver, "last_grasp_result", None)
    if res is None:
        return
    stiff = getattr(res, "estimated_stiffness_adc_per_mm", None)
    stiff_cls = getattr(res, "stiffness_class", "unknown")
    releases = int(getattr(res, "overshoot_releases", 0))
    force_n = getattr(res, "final_force_n", None)
    n_str = f" ({force_n:.2f}N)" if force_n is not None else ""
    stiff_str = f" stiff={stiff_cls}({stiff:.0f})" if stiff is not None else ""
    rel_str = f" rel={releases}" if releases > 0 else ""
    print(
        f"[{prefix}][Tactile] state={res.final_state.value} pos={res.final_position_mm:.1f}mm "
        f"F_total={res.final_force:.0f}{n_str} peak={res.peak_taxel:.0f} "
        f"bal={res.contact_balance:+.2f}{stiff_str}{rel_str} eccentric={res.eccentric_warning} "
        f"({res.reason})"
    )
    pr = getattr(res, "probe_result", None)
    if pr is not None:
        print(
            f"[{prefix}][AUTO PROBE] firmness={pr.firmness_score:.2f} "
            f"buckled={pr.buckling_detected} relax={pr.relaxation_ratio:.2%} "
            f"init_F={pr.recommended_init_force:.0f} hold_cap={pr.recommended_max_hold_force:.0f}"
        )


def _maybe_run_test_lift(
    controller: Any,
    grasp_driver: Any,
    grasp6d: tuple[float, ...],
    retreat6d: Optional[tuple[float, ...]],
    *,
    arm: Any = None,
    n_joints: Optional[int] = None,
    prefix: str = "Grasp",
    gravity_estimator: Optional[ArmGravityPayloadEstimator] = None,
) -> bool:
    """Run optional 2 cm tactile test-lift + differential arm-torque gravity feedforward.

    Returns True when test-lift is disabled/unavailable or succeeds; returns False only if the
    object slipped and lost contact during the micro-lift.
    """
    tl_cfg = getattr(grasp_driver, "test_lift_config", None)
    if (
        tl_cfg is None
        or not getattr(tl_cfg, "enabled", False)
        or not getattr(grasp_driver, "tactile_active", False)
        or not hasattr(grasp_driver, "run_test_lift")
    ):
        return True

    xg, yg, zg, rxg, ryg, rzg = grasp6d
    lift_dist = max(0.005, float(getattr(tl_cfg, "lift_distance_m", 0.02)))
    target_z = zg + lift_dist
    if retreat6d is not None and len(retreat6d) >= 3:
        target_z = min(target_z, float(retreat6d[2]))
    if target_z <= zg + 1e-4:
        return True

    lift_dur = max(0.0, float(getattr(tl_cfg, "lift_duration_s", 0.8)))

    # Scheme 3: Capture static pre-lift arm joint-torque baseline for differential weighing
    ff_cfg = getattr(grasp_driver, "_gravity_ff_config", None)
    if ff_cfg is None:
        ff_cfg = GravityFeedforwardConfig(enabled=True)
    estimator = gravity_estimator
    if estimator is None and ff_cfg.enabled and arm is not None:
        estimator = ArmGravityPayloadEstimator(ff_cfg)
    friction_mu = float(getattr(grasp_driver, "_pending_friction_mu", 0.55) or 0.55)
    baseline = None
    if hasattr(grasp_driver, "last_payload_estimate"):
        setattr(grasp_driver, "last_payload_estimate", None)
    if estimator is not None and ff_cfg.enabled and arm is not None:
        try:
            baseline = estimator.capture_baseline(arm, n_joints=n_joints, controller=controller)
        except Exception as exc:
            print(f"[{prefix}][GravityFF] Baseline capture skipped: {exc}")
            baseline = None

    def _lift_fn() -> bool:
        if not controller.move_to_traj(xg, yg, target_z, rxg, ryg, rzg, duration=lift_dur):
            return False
        wait_motion(controller, lift_dur, extra=0.15 if lift_dur > 0.0 else 0.0, arm=arm, n_joints=n_joints)
        if estimator is not None and baseline is not None and ff_cfg.enabled and arm is not None:
            try:
                est = estimator.estimate_lifted_payload(arm, baseline, n_joints=n_joints, controller=controller)
                est = estimator.apply_feedforward(grasp_driver, est, friction_mu=friction_mu)
                setattr(grasp_driver, "last_payload_estimate", est)
                if est.valid:
                    applied_str = (
                        f" -> target_F={est.applied_target_force:.0f}"
                        if est.applied_target_force is not None
                        else ""
                    )
                    print(
                        f"[{prefix}][GravityFF] W≈{est.estimated_weight_n:.2f}N "
                        f"({est.estimated_mass_kg * 1000.0:.0f}g, mu={friction_mu:.2f}, {est.method}){applied_str}"
                    )
            except Exception as exc:
                print(f"[{prefix}][GravityFF] Estimation skipped: {exc}")
        return True

    def _lower_fn() -> bool:
        if not controller.move_to_traj(xg, yg, zg, rxg, ryg, rzg, duration=lift_dur):
            return False
        wait_motion(controller, lift_dur, extra=0.1 if lift_dur > 0.0 else 0.0, arm=arm, n_joints=n_joints)
        return True

    print(f"[{prefix}][TestLift] Cautious micro-lift +{(target_z - zg) * 1000.0:.0f}mm with slip auto-escalation")
    tl_res = grasp_driver.run_test_lift(
        _lift_fn,
        lower_fn=_lower_fn,
        on_escalate=lambda idx, detail, rd: print(
            f"[{prefix}][TestLift] Slip detected -> escalation #{idx}: {detail} (F_total={rd.total_force:.0f})"
        ),
    )
    if tl_res is None:
        return True
    print(
        f"[{prefix}][TestLift] ok={tl_res.success} slipped={tl_res.slipped} "
        f"escalations={tl_res.escalations} preset={tl_res.final_preset} "
        f"F_total={tl_res.final_force:.0f} ({tl_res.reason})"
    )
    return bool(tl_res.success)


def _apply_tactile_yaml_overrides(
    grasp_driver: Any,
    tactile_raw: Optional[dict[str, Any]],
    preset_name: str,
) -> None:
    """Apply YAML ``preset_profiles[preset_name]``, ``grasp_overrides``, and ``slip_overrides``."""
    if not isinstance(tactile_raw, dict):
        return
    gcfg = getattr(grasp_driver, "grasp_config", None)
    if gcfg is None:
        return

    merged_grasp: dict[str, Any] = {}
    preset_profiles = tactile_raw.get("preset_profiles")
    if isinstance(preset_profiles, dict):
        prof = preset_profiles.get(str(preset_name).lower())
        if isinstance(prof, dict):
            merged_grasp.update(prof)
    extra_grasp = tactile_raw.get("grasp_overrides")
    if isinstance(extra_grasp, dict):
        merged_grasp.update(extra_grasp)

    for key, val in merged_grasp.items():
        if hasattr(gcfg, key):
            cur = getattr(gcfg, key)
            if isinstance(cur, bool):
                setattr(gcfg, key, bool(val))
            elif isinstance(cur, int) and not isinstance(cur, bool):
                setattr(gcfg, key, int(val))
            elif isinstance(cur, float):
                setattr(gcfg, key, float(val))
            else:
                setattr(gcfg, key, val)

    slip_overrides = tactile_raw.get("slip_overrides")
    ctrl = getattr(grasp_driver, "_controller", None)
    slip_det = getattr(ctrl, "slip_detector", None) if ctrl is not None else None
    slip_cfg = getattr(slip_det, "config", None) if slip_det is not None else None
    if isinstance(slip_overrides, dict) and slip_cfg is not None:
        for key, val in slip_overrides.items():
            if hasattr(slip_cfg, key):
                cur = getattr(slip_cfg, key)
                if isinstance(cur, int) and not isinstance(cur, bool):
                    setattr(slip_cfg, key, int(val))
                elif isinstance(cur, float):
                    setattr(slip_cfg, key, float(val))
                else:
                    setattr(slip_cfg, key, val)
        if hasattr(gcfg, "slip_config"):
            gcfg.slip_config = slip_cfg

    auto_overrides = tactile_raw.get("auto_grasp")
    auto_cfg = getattr(gcfg, "auto_config", None)
    if isinstance(auto_overrides, dict) and auto_cfg is not None:
        for key, val in auto_overrides.items():
            if hasattr(auto_cfg, key):
                cur = getattr(auto_cfg, key)
                if isinstance(cur, bool):
                    setattr(auto_cfg, key, bool(val))
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    setattr(auto_cfg, key, int(val))
                elif isinstance(cur, float):
                    setattr(auto_cfg, key, float(val))
                else:
                    setattr(auto_cfg, key, val)


def wrap_grasp_driver_with_tactile(
    base_driver: Any,
    cfg: dict[str, Any],
    *,
    preset_override: Optional[str] = None,
    disable_tactile: bool = False,
) -> Any:
    """Wrap ``GraspDriver`` with ``rebot_tactile.TactileGraspDriverWrapper`` when configured.

    Always preserves ``fallback_on_error`` safety: if ``rebot_tactile`` is unavailable or
    disabled in YAML / CLI, returns ``base_driver`` untouched.
    """
    if disable_tactile:
        return base_driver
    tactile_raw = cfg.get("tactile") if isinstance(cfg, dict) else None
    if not isinstance(tactile_raw, dict) or not tactile_raw.get("enabled", False):
        return base_driver

    tactile_cfg = dict(tactile_raw)
    if preset_override:
        tactile_cfg["preset"] = str(preset_override).lower()

    auto_discover = bool(tactile_cfg.get("auto_discover_ports", True))
    hw_info: Optional[dict[str, Any]] = None
    try:
        from rebot_vlm_tactile_grasp.tactile_hardware import resolve_tactile_ports

        resolved_l, resolved_r, hw_info = resolve_tactile_ports(
            tactile_cfg,
            auto_discover=auto_discover,
            probe=False,
        )
        if hw_info.get("auto_discovered"):
            print(
                f"[Tactile] Auto-discovered {hw_info.get('adapter_summary')} ports: "
                f"left={resolved_l}, right={resolved_r}"
            )
            if hw_info.get("udev_hint"):
                print(f"[Tactile] Tip (pin permanently): {hw_info['udev_hint']}")
        tactile_cfg["left_port"] = resolved_l
        tactile_cfg["right_port"] = resolved_r
    except Exception:
        pass

    fallback = bool(tactile_cfg.get("fallback_on_error", True))
    try:
        from rebot_tactile import TactileGraspDriverWrapper, TactileSystemConfig
    except ImportError as exc:
        if fallback:
            print(f"[Tactile] rebot_tactile not installed ({exc}); using base GraspDriver.")
            return base_driver
        raise

    tcfg = TactileSystemConfig.from_dict(tactile_cfg)
    wrapped_ref: list[Any] = []

    def _on_slip(ev: Any, rd: Any) -> None:
        w = wrapped_ref[0] if wrapped_ref else None
        ctrl = getattr(w, "_controller", None)
        esc_tag = ""
        if ctrl is not None and getattr(ctrl, "last_slip_escalated", False):
            esc_tag = f" [AUTO-ESCALATED -> {ctrl.config.preset_name}]"
        print(
            f"[Tactile] Slip detected ({ev.reason}, F_total={rd.total_force:.0f}){esc_tag} -> tightening"
        )

    wrapped = TactileGraspDriverWrapper.from_config(
        base_driver,
        tcfg,
        on_eccentric=lambda bal, rd: print(
            f"[Tactile] Eccentric contact detected (balance={bal:+.2f}, F_total={rd.total_force:.0f})"
        ),
        on_slip=_on_slip,
    )
    wrapped_ref.append(wrapped)
    if hw_info is not None:
        setattr(wrapped, "tactile_hardware_info", hw_info)
    _apply_tactile_yaml_overrides(wrapped, tactile_raw, str(tactile_cfg.get("preset", "standard")).lower())
    return wrapped


def apply_tactile_preset_for_label(
    grasp_driver: Any,
    cfg: dict[str, Any],
    target_label: Optional[str],
    *,
    explicit_preset: Optional[str] = None,
) -> Optional[str]:
    """Select tactile grasp preset from explicit CLI override or YAML ``tactile.class_presets``."""
    if not hasattr(grasp_driver, "set_preset"):
        return None
    tactile_raw = cfg.get("tactile") if isinstance(cfg, dict) else None
    default_preset = str((tactile_raw or {}).get("preset", "standard")).lower()

    chosen = str(explicit_preset).lower() if explicit_preset else default_preset
    if not explicit_preset and target_label and isinstance(tactile_raw, dict):
        label_norm = str(target_label).strip().lower()
        class_presets = tactile_raw.get("class_presets") or {}
        matched = None
        for preset_name, labels in class_presets.items():
            if not isinstance(labels, (list, tuple, set)):
                continue
            norm_labels = [str(item).strip().lower() for item in labels if str(item).strip()]
            if label_norm in norm_labels or any(item in label_norm for item in norm_labels):
                matched = str(preset_name).lower()
                break
        if matched is not None:
            chosen = matched

    try:
        from rebot_tactile import GraspPreset

        preset_enum = GraspPreset(chosen)
    except Exception:
        return None

    grasp_driver.set_preset(preset_enum)
    _apply_tactile_yaml_overrides(grasp_driver, tactile_raw, preset_enum.value)
    gcfg = getattr(grasp_driver, "grasp_config", None)
    force_info = (
        f" [target={gcfg.target_force:.0f}, peak<={gcfg.max_peak_taxel:.0f}, hold<={gcfg.max_hold_force:.0f}]"
        if gcfg is not None
        else ""
    )
    print(f"[Tactile] Active grasp preset -> {preset_enum.value} (target={target_label or 'default'}){force_info}")
    return preset_enum.value


def execute_grasp_sequence(
    controller: Any,
    grasp_driver: Any,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    retreat6d: Optional[tuple[float, ...]],
    ready_cfg: dict[str, Any],
    *,
    motion_cfg: Optional[dict[str, Any]] = None,
    dry_run: bool = False,
    confirm_motion: bool = False,
    arm: Any = None,
    n_joints: Optional[int] = None,
) -> bool:
    """Execute open -> pregrasp -> grasp -> close -> retreat -> ready."""
    xg, yg, zg, rxg, ryg, rzg = grasp6d
    xp, yp, zp, rxp, ryp, rzp = pre6d
    print(f"[Grasp] pregrasp xyz=({xp:+.3f},{yp:+.3f},{zp:+.3f}) rpy=({rxp:+.3f},{ryp:+.3f},{rzp:+.3f})")
    print(f"[Grasp] grasp    xyz=({xg:+.3f},{yg:+.3f},{zg:+.3f}) rpy=({rxg:+.3f},{ryg:+.3f},{rzg:+.3f})")
    if retreat6d is not None:
        xr, yr, zr, rxr, ryr, rzr = retreat6d
        print(f"[Grasp] retreat  xyz=({xr:+.3f},{yr:+.3f},{zr:+.3f}) rpy=({rxr:+.3f},{ryr:+.3f},{rzr:+.3f})")

    if dry_run:
        print("[Grasp] dry run; skip motion")
        return False

    if not _confirm(
        "YES",
        "[Safety] Type YES to allow grasp/gripper motion; anything else cancels: ",
        confirm_motion,
    ):
        print("[Grasp] Motion cancelled by user")
        return False

    mcfg = motion_cfg or {}
    pre_duration = float(mcfg.get("pregrasp_duration_s", 2.5))
    grasp_duration = float(mcfg.get("grasp_duration_s", 2.0))
    retreat_duration = float(mcfg.get("retreat_duration_s", 2.0))
    ready_duration = float(mcfg.get("ready_duration_s", ready_cfg.get("duration", 3.0)))

    print("[Grasp] Open gripper")
    grasp_driver.open_gripper()

    print("[Grasp] Move to pregrasp")
    if not controller.move_to_traj(xp, yp, zp, rxp, ryp, rzp, duration=pre_duration):
        print("[Grasp] Pregrasp IK failed")
        return False
    wait_motion(controller, pre_duration, arm=arm, n_joints=n_joints)

    print("[Grasp] Move to grasp")
    if not controller.move_to_traj(xg, yg, zg, rxg, ryg, rzg, duration=grasp_duration):
        print("[Grasp] Grasp IK failed; returning to ready")
        move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
        return False
    wait_motion(controller, grasp_duration, arm=arm, n_joints=n_joints)

    print("[Grasp] Closing")
    ok = _call_driver_grasp(grasp_driver)
    _log_tactile_grasp_result("Grasp", grasp_driver)
    if ok:
        ok = _maybe_run_test_lift(
            controller,
            grasp_driver,
            grasp6d,
            retreat6d,
            arm=arm,
            n_joints=n_joints,
            prefix="Grasp",
        )
    print("[Grasp] Holding object" if ok else "[Grasp] Empty grasp")

    if retreat6d is not None:
        xr, yr, zr, rxr, ryr, rzr = retreat6d
        print("[Grasp] Retreat")
        if controller.move_to_traj(xr, yr, zr, rxr, ryr, rzr, duration=retreat_duration):
            wait_motion(controller, retreat_duration, arm=arm, n_joints=n_joints)

    if ok and not _gripper_still_holding(grasp_driver):
        print("[Grasp] Object slipped during retreat")
        ok = False

    print("[Grasp] Return ready")
    move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
    if ok and not _gripper_still_holding(grasp_driver):
        print("[Grasp] Object slipped during return to ready")
        ok = False
    return ok


def execute_pick_and_place_sequence(
    controller: Any,
    grasp_driver: Any,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    retreat6d: tuple[float, ...],
    pre_place6d: tuple[float, ...],
    place6d: tuple[float, ...],
    ready_cfg: dict[str, Any],
    place_cfg: dict[str, Any],
    *,
    dry_run: bool = False,
    confirm_motion: bool = False,
    arm: Any = None,
    n_joints: Optional[int] = None,
) -> bool:
    """Execute pick -> retreat -> ready -> pre-place -> place -> release -> pre-place -> ready."""
    labels = (
        ("pregrasp", pre6d),
        ("grasp", grasp6d),
        ("retreat", retreat6d),
        ("pre-place", pre_place6d),
        ("place/release", place6d),
    )
    for name, pose in labels:
        print(
            f"[Place plan] {name:13s} xyz=({pose[0]:+.3f},{pose[1]:+.3f},{pose[2]:+.3f}) "
            f"rpy=({pose[3]:+.3f},{pose[4]:+.3f},{pose[5]:+.3f})"
        )

    if dry_run:
        print("[Place plan] dry run; skip all grasp/place/gripper motions")
        return True

    if not _confirm(
        "YES",
        "[Safety] Type YES to grasp and lift; anything else cancels before gripper motion: ",
        confirm_motion,
    ):
        print("[Safety] Grasp cancelled before gripper motion")
        return False

    pre_duration = float(place_cfg.get("pregrasp_duration_s", 1.5))
    grasp_duration = float(place_cfg.get("grasp_duration_s", 1.2))
    retreat_duration = float(place_cfg.get("retreat_duration_s", 1.5))
    ready_duration = float(place_cfg.get("ready_duration_s", 2.0))
    pre_place_duration = float(place_cfg.get("pre_place_duration_s", 2.0))
    place_duration = float(place_cfg.get("place_duration_s", 1.2))
    retract_to_pre_place = bool(place_cfg.get("retract_to_pre_place", True))

    print("[Pick] Open gripper")
    grasp_driver.open_gripper()

    print("[Pick] Move to pregrasp")
    if not controller.move_to_traj(*pre6d, duration=pre_duration):
        print("[Pick] Pregrasp controller/IK failed")
        return False
    wait_motion(controller, pre_duration, arm=arm, n_joints=n_joints)

    print("[Pick] Move to grasp")
    if not controller.move_to_traj(*grasp6d, duration=grasp_duration):
        print("[Pick] Grasp controller/IK failed; returning to ready")
        move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
        return False
    wait_motion(controller, grasp_duration, arm=arm, n_joints=n_joints)

    print("[Pick] Close gripper")
    grasp_ok = _call_driver_grasp(grasp_driver)
    _log_tactile_grasp_result("Pick", grasp_driver)
    if grasp_ok:
        grasp_ok = _maybe_run_test_lift(
            controller,
            grasp_driver,
            grasp6d,
            retreat6d,
            arm=arm,
            n_joints=n_joints,
            prefix="Pick",
        )
    if not grasp_ok:
        print("[Pick] Empty grasp; retreating vertically before returning to ready")
        if controller.move_to_traj(*retreat6d, duration=retreat_duration):
            wait_motion(controller, retreat_duration, arm=arm, n_joints=n_joints)
        move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
        return False

    print("[Pick] Holding object; retreat")
    if not controller.move_to_traj(*retreat6d, duration=retreat_duration):
        print("[Pick] Retreat failed; object remains held, inspect the arm before continuing")
        return False
    wait_motion(controller, retreat_duration, arm=arm, n_joints=n_joints)

    if not _gripper_still_holding(grasp_driver):
        print("[Pick] Object lost during retreat; returning to ready without placement")
        move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
        return False

    print("[Pick] Transfer to ready with object")
    move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)

    if not _gripper_still_holding(grasp_driver):
        print("[Pick] Object lost while moving to ready; placement aborted")
        return False

    if not _confirm(
        "PLACE",
        "[Safety] Object is held at ready. Type PLACE to move to container and release; anything else cancels: ",
        confirm_motion,
    ):
        print("[Safety] Place cancelled; object remains held at ready and is NOT released automatically")
        return False

    print("[Place] Move to pre-place")
    if not controller.move_to_traj(*pre_place6d, duration=pre_place_duration):
        print("[Place] Pre-place failed; object remains held at ready")
        return False
    wait_motion(controller, pre_place_duration, arm=arm, n_joints=n_joints)

    print("[Place] Move to release pose")
    if not controller.move_to_traj(*place6d, duration=place_duration):
        print("[Place] Place failed; return to ready with object")
        move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
        return False
    wait_motion(controller, place_duration, arm=arm, n_joints=n_joints)

    print("[Place] Release object into container")
    grasp_driver.open_gripper(timeout=2.0)
    time.sleep(float(place_cfg.get("release_wait_s", 0.5)))

    if retract_to_pre_place:
        print("[Place] Retract vertically to pre-place")
        if controller.move_to_traj(*pre_place6d, duration=place_duration):
            wait_motion(controller, place_duration, arm=arm, n_joints=n_joints)

    print("[Place] Return ready")
    move_ready(controller, ready_cfg, duration_override=ready_duration, arm=arm, n_joints=n_joints)
    grasp_driver.open_gripper(distance_m=0.0, timeout=2.0)
    return True


class RobotSession:
    """Managed lifecycle for reBotArm + RebotArmEndPose + GraspDriver + IkChecker.

    In ``dry_run=True`` mode, grasp/place/gripper motions are disabled and
    startup stays at the current pose unless ``move_ready_in_dry_run=True``.
    On exit, ``safe_home()`` ALWAYS runs before disabling motors (no-op if the
    arm is already parked at zero) so a brakeless arm never drops under gravity.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        dry_run: bool = False,
        move_ready_in_dry_run: bool = False,
        init_ik: bool = True,
        tactile_preset: Optional[str] = None,
        disable_tactile: bool = False,
    ) -> None:
        self._cfg = cfg
        self._robot_cfg = cfg.get("robot", {})
        self._ready_cfg = self._robot_cfg.get(
            "ready_pose",
            {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
        )
        self.dry_run = bool(dry_run)
        self.move_ready_in_dry_run = bool(move_ready_in_dry_run)
        self._init_ik = bool(init_ik)
        self._tactile_preset = tactile_preset
        self._disable_tactile = bool(disable_tactile)

        self.arm: Any = None
        self.controller: Any = None
        self.grasp_driver: Any = None
        self.ik_checker: Optional[IkChecker] = None
        self.controller_mode: str = ""
        self._started = False

    @property
    def ready_cfg(self) -> dict[str, Any]:
        return self._ready_cfg

    @property
    def n_joints(self) -> Optional[int]:
        if self.arm is None:
            return None
        arm_group = self.arm.groups.get("arm")
        return arm_group.num_joints if arm_group is not None else None

    def start(self) -> "RobotSession":
        from rebot_vlm_tactile_grasp.robot_runtime.drivers.robot.grasp_driver import GraspDriver, prioritize_env_pinocchio, selected_arm_config

        prioritize_env_pinocchio()
        from reBotArm_control_py.actuator import RebotArm
        from reBotArm_control_py.controllers import RebotArmEndPose

        selected = selected_arm_config(self._robot_cfg.get("repo_root"))
        self.controller_mode = selected.controller_mode
        self.arm = RebotArm()
        self.controller = RebotArmEndPose(self.arm, arm_control_mode=selected.controller_mode)
        base_grasp_driver = GraspDriver(
            self.arm,
            self.controller,
            gripper_config=self._robot_cfg.get("gripper"),
            repo_root=self._robot_cfg.get("repo_root"),
        )
        self.grasp_driver = wrap_grasp_driver_with_tactile(
            base_grasp_driver,
            self._cfg,
            preset_override=self._tactile_preset,
            disable_tactile=self._disable_tactile,
        )
        self.grasp_driver.start()
        self._started = True
        if self._init_ik:
            self.ik_checker = IkChecker(self.arm)
        print(f"[Robot] mode: {selected.controller_mode}")
        if getattr(self.grasp_driver, "tactile_active", False):
            tcfg = self._cfg.get("tactile", {})
            active_preset = self._tactile_preset or tcfg.get("preset", "standard")
            hw_info = getattr(self.grasp_driver, "tactile_hardware_info", None) or {}
            adapter_str = hw_info.get("adapter_summary", "USB-TTL")
            l_meta = hw_info.get("left") or {}
            r_meta = hw_info.get("right") or {}
            l_disp = l_meta.get("configured_port") or tcfg.get("left_port")
            if l_meta.get("resolved_device") and l_meta.get("resolved_device") != l_disp:
                l_disp = f"{l_disp}->{l_meta['resolved_device']}"
            r_disp = r_meta.get("configured_port") or tcfg.get("right_port")
            if r_meta.get("resolved_device") and r_meta.get("resolved_device") != r_disp:
                r_disp = f"{r_disp}->{r_meta['resolved_device']}"
            print(
                f"[Tactile] Active (adapter={adapter_str}, preset={active_preset}, "
                f"slip_guard={getattr(self.grasp_driver, 'enable_slip_guard', False)}, "
                f"left={l_disp}, right={r_disp})"
            )
        elif (
            not self._disable_tactile
            and isinstance(self._cfg.get("tactile"), dict)
            and self._cfg["tactile"].get("enabled", False)
        ):
            print("[Tactile] Inactive; running in safe motor-torque GraspDriver fallback mode")

        if self.dry_run:
            if self.move_ready_in_dry_run:
                print("[Robot] dry-run: move to ready observation pose only; grasp and gripper motions disabled")
                self.move_ready()
            else:
                print("[Robot] dry-run: stay at current observation pose; grasp and gripper motions disabled")
        else:
            print("[Robot] Move ready")
            self.move_ready()
        return self

    def move_ready(self, duration_override: Optional[float] = None) -> bool:
        return move_ready(
            self.controller,
            self._ready_cfg,
            duration_override=duration_override,
            arm=self.arm,
            n_joints=self.n_joints,
        )

    def get_tcp_pose(self) -> np.ndarray:
        return self.grasp_driver.get_tcp_pose()

    def close(self) -> None:
        if not self._started and self.arm is None:
            return
        # NEVER disable motors without safe_home() on a brakeless arm: if the
        # arm is elevated (e.g. after --move-ready), disabling torque directly
        # causes the arm to drop under gravity. When already at zero, safe_home()
        # returns immediately without moving.
        safe_home = True
        release = not self.dry_run
        if self.dry_run:
            print("\n[Exit] Dry-run cleanup: safe-homing arm before motor disable (gripper motion skipped)")
        else:
            print("\n[Exit] Release gripper and safe-home arm")

        try:
            if self.grasp_driver is not None:
                self.grasp_driver.stop(safe_home=safe_home, release=release)
            elif self.controller is not None and getattr(self.controller, "_running", False):
                self.controller.end()
            elif self.arm is not None:
                self.arm.disconnect()
        except Exception as exc:
            print(f"[Exit] {exc}")
        finally:
            self._started = False

    def __enter__(self) -> "RobotSession":
        return self.start()

    def __exit__(self, *_) -> None:
        self.close()
