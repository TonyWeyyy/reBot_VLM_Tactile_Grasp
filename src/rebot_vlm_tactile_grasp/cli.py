"""Command-line utility (`rebot-vlm-grasp`) for backend health checks, single-image analysis, and demos."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

from rebot_tactile import DualTactileReader, MockSEN0705Sensor, SimulatedB601Gripper, TactileGraspController

from . import __version__
from .backends import create_vlm_backend
from .config import VLMGraspConfig
from .pipeline import VLMTactileGraspPipeline
from .schemas import CandidateObject
from .tactile_hardware import summarize_tactile_hardware


def _load_cfg(args: argparse.Namespace) -> VLMGraspConfig:
    return VLMGraspConfig.from_yaml(
        getattr(args, "config", None),
        backend_override=getattr(args, "backend", None),
        model_override=getattr(args, "model", None),
        base_url_override=getattr(args, "base_url", None),
    )


def _cmd_check(args: argparse.Namespace) -> int:
    from pathlib import Path
    import yaml

    cfg = _load_cfg(args)
    names = [args.backend] if args.backend else list(cfg.backends.keys())
    all_ok = True
    print(f"rebot-vlm-grasp v{__version__} | Active default backend: {cfg.active_backend}")
    for name in names:
        backend = create_vlm_backend(cfg, backend_name=name)
        ok, msg = backend.health_check()
        icon = "✅" if ok else "❌"
        print(f"  {icon} [{name:9s}] {msg}")
        if name == cfg.active_backend and not ok:
            all_ok = False

    # Tactile hardware check (CH343P / CP2102 USB-TTL & /dev/tactile_* symlinks)
    hw_rel = cfg.integration.get("hardware_config") or "configs/robot_hardware.yaml"
    hw_path = Path(args.hardware_config) if getattr(args, "hardware_config", None) else cfg.resolve_path(hw_rel)
    tactile_cfg = {}
    if hw_path.is_file():
        try:
            raw_hw = yaml.safe_load(hw_path.read_text(encoding="utf-8")) or {}
            tactile_cfg = raw_hw.get("tactile") or {}
        except Exception:
            tactile_cfg = {}

    probe_tac = bool(getattr(args, "probe_tactile", False))
    hw = summarize_tactile_hardware(tactile_cfg, probe=probe_tac)
    print(
        f"\nTactile hardware (rebot-tactile v{hw.get('rebot_tactile_version', 'unknown')}): "
        f"{hw.get('adapter_summary', 'Not detected')}"
    )
    for side in ("left", "right"):
        info = hw.get(side) or {}
        icon = "✅" if info.get("exists") else "⚠️"
        cfg_p = info.get("configured_port") or "null"
        res_p = info.get("resolved_device")
        dev_str = f"{cfg_p} -> {res_p}" if (res_p and res_p != cfg_p) else str(cfg_p)
        extras = []
        if info.get("adapter"):
            extras.append(f"{info['adapter']}({info.get('vid_pid') or ''})")
        if info.get("serial_number"):
            extras.append(f"SN={info['serial_number']}")
        if info.get("is_sen0705") is True:
            extras.append(f"SEN0705 fw={info.get('firmware_version')}")
        elif info.get("is_sen0705") is False:
            extras.append("SEN0705=no-reply")
        extra_str = f" [{' '.join(extras)}]" if extras else ""
        print(f"  {icon} [{side:5s}] {dev_str}{extra_str}")
    if hw.get("udev_hint"):
        print(f"  ℹ️  Pin ports permanently:\n     {hw['udev_hint']}")

    return 0 if all_ok else 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if getattr(args, "stepless_auto", False):
        cfg.policy.stepless_auto_mode = True
    pipe = VLMTactileGraspPipeline(cfg)
    plan_res = pipe.plan_grasp(args.image, args.instruction)
    output = {
        "backend": plan_res.assessment.raw_backend,
        "model": plan_res.assessment.raw_model,
        "latency_s": round(plan_res.assessment.latency_s, 3),
        "assessment": plan_res.assessment.to_dict(),
        "grasp_prior": plan_res.policy_plan.grasp_prior_summary,
        "policy_plan": {
            "preset_name": plan_res.policy_plan.preset_name,
            "stepless_auto": plan_res.policy_plan.stepless_auto,
            "gravity_feedforward_enabled": plan_res.policy_plan.gravity_feedforward_enabled,
            "grasp_strategy": plan_res.policy_plan.grasp_strategy,
            "target_force": plan_res.policy_plan.target_force,
            "max_peak_taxel": plan_res.policy_plan.max_peak_taxel,
            "max_hold_force": plan_res.policy_plan.max_hold_force,
            "max_torque_nm": plan_res.policy_plan.max_torque_nm,
            "kp_scale": plan_res.policy_plan.kp_scale,
            "enable_test_lift": plan_res.policy_plan.enable_test_lift,
            "memory_applied": plan_res.policy_plan.memory_applied,
            "notes": plan_res.policy_plan.notes,
        },
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import numpy as np

    cfg = _load_cfg(args)
    if not args.backend:
        cfg.active_backend = "mock"
    if getattr(args, "stepless_auto", False):
        cfg.policy.stepless_auto_mode = True
    pipe = VLMTactileGraspPipeline(cfg)

    fake_img = np.full((480, 640, 3), 230, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "paper coffee cup", 0.94, (90, 150, 210, 340), width_cm=7.2, height_cm=9.5),
        CandidateObject(1, "water bottle", 0.91, (360, 80, 470, 360), width_cm=6.8, height_cm=21.0),
        CandidateObject(2, "red block", 0.96, (240, 260, 330, 350), width_cm=5.0, height_cm=5.0),
    ]
    plan_res = pipe.plan_grasp(fake_img, args.instruction, candidates=candidates)
    a = plan_res.assessment
    p = plan_res.policy_plan
    print(
        f"[VLM:{a.raw_backend}] target='{a.target_name}' (#{a.selected_candidate_id}) | "
        f"material={a.material} | fragility={a.fragility_score}/5 | strategy={p.grasp_strategy}"
    )
    print(
        f"[Policy] preset={p.preset_name} auto={p.stepless_auto} target_force={p.target_force:.0f} "
        f"peak<={p.max_peak_taxel:.0f} kp_scale={p.kp_scale:.2f} test_lift={p.enable_test_lift}"
    )
    print(f"[Reason] {a.reasoning}")

    left = MockSEN0705Sensor("left", baseline_offset=0.0, noise_std=1.0)
    right = MockSEN0705Sensor("right", baseline_offset=0.0, noise_std=1.0)
    gripper = SimulatedB601Gripper(
        left_sensor=left,
        right_sensor=right,
        initial_position_mm=78.0,
        object_width_mm=44.0,
        object_stiffness_adc_per_mm=620.0,
        object_torque_nm_per_mm=0.2,
    )
    with DualTactileReader(left=left, right=right, sample_rate_hz=50.0) as reader:
        ctrl = TactileGraspController(reader, gripper, plan_res.grasp_config)
        g_res = ctrl.grasp(prior=plan_res.grasp_prior)
        print(
            f"[Tactile] ok={g_res.success} pos={g_res.final_position_mm:.1f}mm "
            f"F={g_res.final_force:.0f} stiff={g_res.stiffness_class} releases={g_res.overshoot_releases}"
        )
        if g_res.probe_result is not None:
            pr = g_res.probe_result
            print(
                f"[AUTO PROBE] firmness={pr.firmness_score:.2f} buckled={pr.buckling_detected} "
                f"relax={pr.relaxation_ratio:.2%} init_F={pr.recommended_init_force:.0f} "
                f"hold_cap={pr.recommended_max_hold_force:.0f}"
            )
        sim_w = getattr(args, "simulate_weight_n", None)
        measured_weight_n = None
        if g_res.success and sim_w is not None and float(sim_w) > 0.0:
            measured_weight_n = float(sim_w)
            mu = float(plan_res.grasp_prior.friction_mu_hint) if plan_res.grasp_prior else 0.55
            new_target = ctrl.apply_gravity_feedforward(
                measured_weight_n,
                friction_mu=mu,
                safety_factor=cfg.policy.gravity_feedforward_safety_factor,
            )
            print(
                f"[GravityFF] simulated W={measured_weight_n:.2f}N (mu={mu:.2f}) -> target_F={new_target:.0f}"
            )
        tl_res = None
        if g_res.success and plan_res.test_lift_config.enabled:
            def _sim_lift() -> bool:
                time.sleep(0.03)
                if args.simulate_slip:
                    gripper.inject_slip(cop_length_shift=0.9, force_scale=0.65)
                time.sleep(0.06)
                return True

            tl_res = ctrl.test_lift_and_adapt(_sim_lift, config=plan_res.test_lift_config)
            print(
                f"[TestLift] ok={tl_res.success} slipped={tl_res.slipped} "
                f"escalations={tl_res.escalations} final_preset={tl_res.final_preset} "
                f"F={tl_res.final_force:.0f}"
            )
        entry = pipe.record_execution_outcome(
            plan_res,
            g_res,
            tl_res,
            measured_weight_n=measured_weight_n,
        )
        if entry is not None:
            print(f"[Memory] Saved lesson -> {pipe.memory.path} (total={len(pipe.memory)})")
        ctrl.release()
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    pipe = VLMTactileGraspPipeline(cfg, backend=create_vlm_backend(cfg, backend_name="mock"))
    if args.clear:
        pipe.memory.clear()
        print(f"Cleared grasp memory at {pipe.memory.path}")
        return 0
    entries = pipe.memory.list_recent(limit=args.limit)
    if not entries:
        print(f"No memory entries recorded yet ({pipe.memory.path}).")
        return 0
    for idx, e in enumerate(entries, 1):
        print(
            f"{idx:2d}. [{e.timestamp}] {e.target_name} ({e.material}) | "
            f"{e.initial_preset} -> {e.final_preset} | F={e.final_force:.0f} peak={e.peak_taxel:.0f} | "
            f"stiff={e.measured_stiffness_class} | slipped={e.slipped} esc={e.escalations} ok={e.success}"
        )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rebot-vlm-grasp",
        description="VLM-guided physical-property reasoning + 6-level adaptive tactile grasping CLI (v2.0 CH343P)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default=None, help="Path to vlm_grasp.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check VLM backend connectivity and CH343P/CP2102 tactile hardware")
    p_chk.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default=None)
    p_chk.add_argument("--model", default=None)
    p_chk.add_argument("--base-url", default=None)
    p_chk.add_argument("--hardware-config", default=None, help="Path to robot_hardware.yaml")
    p_chk.add_argument("--probe-tactile", action="store_true", help="Actively probe SEN0705 Modbus sensors on USB-TTL ports")
    p_chk.set_defaults(func=_cmd_check)

    p_ana = sub.add_parser("analyze", help="Analyze a single image with VLM and print force policy JSON")
    p_ana.add_argument("image", help="Path to RGB image (JPG/PNG)")
    p_ana.add_argument("--instruction", default="Pick up the main object on the table.")
    p_ana.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default=None)
    p_ana.add_argument("--model", default=None)
    p_ana.add_argument("--base-url", default=None)
    p_ana.add_argument("--stepless-auto", action="store_true", help="Enable Scheme 3 stepless AUTO + GraspPrior mode")
    p_ana.set_defaults(func=_cmd_analyze)

    p_demo = sub.add_parser("demo", help="Run full offline VLM -> 6-level/AUTO tactile -> test-lift -> memory demo")
    p_demo.add_argument("--instruction", default="轻轻拿走那个浅蓝色的纸杯")
    p_demo.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default=None)
    p_demo.add_argument("--model", default=None)
    p_demo.add_argument("--base-url", default=None)
    p_demo.add_argument("--stepless-auto", action="store_true", help="Use Scheme 3 stepless AUTO + GraspPrior mode")
    p_demo.add_argument("--simulate-weight-n", type=float, default=None, help="Simulate lifted payload weight (N) for gravity feedforward")
    p_demo.add_argument("--simulate-slip", action="store_true", help="Inject slip during test-lift to see auto-escalation")
    p_demo.set_defaults(func=_cmd_demo)

    p_mem = sub.add_parser("memory", help="Inspect or clear learned tactile grasp memory")
    p_mem.add_argument("--limit", type=int, default=15)
    p_mem.add_argument("--clear", action="store_true")
    p_mem.set_defaults(func=_cmd_memory)

    p_web = sub.add_parser("web", help="Launch the interactive multi-turn VLM + RGB-D + Tactile Web Console")
    p_web.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default=None)
    p_web.add_argument("--hardware-config", default=None, help="Path to standalone robot_hardware.yaml")
    p_web.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=None, help="Bind port (default 8088)")
    p_web.add_argument("--estimator", choices=("anygrasp", "graspnet"), default="anygrasp")
    p_web.add_argument("--mock", action="store_true", help="Run full interactive mock simulation without physical robot")
    p_web.add_argument("--dry-run", action="store_true", help="Start in dry-run mode (plan without moving arm)")
    p_web.add_argument("--no-move-ready", action="store_true", help="Skip moving to ready pose on startup")
    p_web.set_defaults(func=_cmd_web)

    args = parser.parse_args(argv)
    return int(args.func(args))


def _cmd_web(args: argparse.Namespace) -> int:
    from pathlib import Path
    from .web.server import run_web_console

    return run_web_console(
        config_path=Path(args.config) if getattr(args, "config", None) else None,
        hardware_config_path=Path(args.hardware_config) if getattr(args, "hardware_config", None) else None,
        backend_override=getattr(args, "backend", None),
        host=getattr(args, "host", None),
        port=getattr(args, "port", None),
        mock_hardware=bool(getattr(args, "mock", False)),
        estimator=str(getattr(args, "estimator", "anygrasp")),
        dry_run=True if getattr(args, "dry_run", False) else None,
        move_ready_on_start=not bool(getattr(args, "no_move_ready", False)),
    )


def main_web(argv: Optional[list[str]] = None) -> int:
    """Direct entrypoint for `rebot-vlm-web`."""
    return main(["web"] + list(argv if argv is not None else sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
