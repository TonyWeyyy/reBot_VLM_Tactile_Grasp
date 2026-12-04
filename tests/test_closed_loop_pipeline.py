"""End-to-end closed-loop tests: VLM prior -> 6-level tactile grasp -> test-lift escalation -> memory learning."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from rebot_tactile import (
    DualTactileReader,
    MockSEN0705Sensor,
    SimulatedB601Gripper,
    TactileGraspController,
)
from rebot_vlm_tactile_grasp import (
    CandidateObject,
    GraspMemoryStore,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
)
from rebot_vlm_tactile_grasp.cli import main as cli_main


def test_closed_loop_vlm_tactile_test_lift_and_second_attempt_learning(tmp_path: Path):
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    mem = GraspMemoryStore(tmp_path / "grasp_memory.json", enabled=True)
    pipe = VLMTactileGraspPipeline(cfg, memory=mem)

    frame = np.full((320, 480, 3), 220, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "paper coffee cup", 0.94, (60, 80, 170, 260), width_cm=7.0, height_cm=9.5),
        CandidateObject(1, "red block", 0.96, (280, 160, 360, 250), width_cm=5.0, height_cm=5.0),
    ]

    # Attempt 1: VLM picks paper cup (#0) -> starts at fragile + upright_side_grasp + test_lift=True
    plan1 = pipe.plan_grasp(frame, "轻轻拿走那个纸杯", candidates=candidates)
    assert plan1.selected_candidate is not None and plan1.selected_candidate.candidate_id == 0
    assert plan1.policy_plan.preset_name == "fragile"
    assert plan1.policy_plan.grasp_strategy == "upright_side_grasp"
    assert plan1.test_lift_config.enabled is True

    # Simulate unexpected liquid inside cup -> slips during 2 cm test-lift -> escalates to soft!
    left = MockSEN0705Sensor("left", baseline_offset=0.0, noise_std=0.0)
    right = MockSEN0705Sensor("right", baseline_offset=0.0, noise_std=0.0)
    gripper = SimulatedB601Gripper(
        left_sensor=left,
        right_sensor=right,
        initial_position_mm=70.0,
        object_width_mm=44.0,
        object_stiffness_adc_per_mm=520.0,
        object_torque_nm_per_mm=0.2,
    )
    plan1.grasp_config.auto_tare = False
    plan1.test_lift_config.hold_observe_s = 0.10

    with DualTactileReader(left=left, right=right, sample_rate_hz=100.0) as reader:
        ctrl = TactileGraspController(reader, gripper, plan1.grasp_config)
        g1 = ctrl.grasp()
        assert g1.success is True

        def _lift_slip() -> bool:
            time.sleep(0.03)
            gripper.inject_slip(cop_length_shift=0.9, force_scale=0.65)
            time.sleep(0.06)
            return True

        tl1 = ctrl.test_lift_and_adapt(_lift_slip, config=plan1.test_lift_config)
        assert tl1.success is True
        assert tl1.slipped is True
        assert tl1.escalations >= 1
        assert tl1.final_preset == "soft"

        entry = pipe.record_execution_outcome(plan1, g1, tl1)
        assert entry is not None
        assert entry.final_preset == "soft"
        assert entry.slipped is True

    # Attempt 2: Grasp the same cup again -> memory immediately upgrades plan to soft!
    plan2 = pipe.plan_grasp(frame, "再拿一次纸杯", candidates=candidates)
    assert plan2.memory_match is not None
    assert plan2.policy_plan.memory_applied is True
    assert plan2.policy_plan.preset_name == "soft"
    assert plan2.grasp_config.target_force > plan1.grasp_config.target_force


def test_cli_check_and_demo_mock(tmp_path: Path):
    import yaml

    cfg_src = Path(__file__).resolve().parents[1] / "configs" / "vlm_grasp.yaml"
    raw = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    raw["memory"]["path"] = str(tmp_path / "cli_demo_memory.json")
    tmp_cfg = tmp_path / "vlm_grasp.yaml"
    tmp_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    assert cli_main(["--config", str(tmp_cfg), "check", "--backend", "mock"]) == 0
    assert (
        cli_main(
            [
                "--config",
                str(tmp_cfg),
                "demo",
                "--backend",
                "mock",
                "--instruction",
                "把纸杯拿起来",
                "--simulate-slip",
            ]
        )
        == 0
    )


def test_record_execution_outcome_captures_transport_escalation_and_drop(tmp_path: Path):
    from rebot_tactile import GraspResult, GraspState, TestLiftResult

    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    mem = GraspMemoryStore(tmp_path / "transport_memory.json", enabled=True)
    pipe = VLMTactileGraspPipeline(cfg, memory=mem)

    frame = np.full((240, 320, 3), 210, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "paper coffee cup", 0.95, (40, 60, 140, 210), width_cm=7.0, height_cm=9.5),
    ]
    plan = pipe.plan_grasp(frame, "轻轻拿走纸杯", candidates=candidates)

    grasp_ok = GraspResult(
        success=True,
        final_state=GraspState.HOLDING,
        reason="ok",
        final_position_mm=58.0,
        final_force=260.0,
        peak_taxel=120.0,
        contact_balance=0.0,
        eccentric_warning=False,
        elapsed_s=1.0,
        preset_name="fragile",
        estimated_stiffness_adc_per_mm=180.0,
        stiffness_class="soft",
    )
    tl_ok = TestLiftResult(
        success=True,
        slipped=False,
        escalations=0,
        final_force=310.0,
        peak_taxel=135.0,
        final_position_mm=58.0,
        reason="Test-lift stable",
        final_preset="fragile",
    )

    # Case 1: Mid-air drop during Return ready (even though grasp + test-lift looked ok)
    drop_entry = pipe.record_execution_outcome(
        plan,
        grasp_ok,
        tl_ok,
        sequence_success=False,
        transport_slip_recoveries=3,
        transport_slip_escalations=0,
        final_preset_override="fragile",
        final_force_override=0.0,
    )
    assert drop_entry is not None
    assert drop_entry.success is False
    assert drop_entry.slipped is True
    assert drop_entry.final_force == 310.0

    # Case 2: Mid-air slip auto-escalated fragile -> soft and held successfully through Return ready
    saved_entry = pipe.record_execution_outcome(
        plan,
        grasp_ok,
        tl_ok,
        sequence_success=True,
        transport_slip_recoveries=2,
        transport_slip_escalations=1,
        final_preset_override="soft",
        final_force_override=680.0,
        final_peak_taxel_override=260.0,
    )
    assert saved_entry is not None
    assert saved_entry.success is True
    assert saved_entry.slipped is True
    assert saved_entry.escalations == 1
    assert saved_entry.final_preset == "soft"
    assert saved_entry.final_force == 680.0
    assert saved_entry.peak_taxel == 260.0

    # Next plan for the same cup should immediately adopt the successful escalated preset (`soft`)
    plan_next = pipe.plan_grasp(frame, "再拿走纸杯", candidates=candidates)
    assert plan_next.policy_plan.memory_applied is True
    assert plan_next.policy_plan.preset_name == "soft"
