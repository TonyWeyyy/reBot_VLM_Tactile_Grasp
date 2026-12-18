#!/usr/bin/env python3
"""Example 02: Full offline Phase 3 closed-loop learning demo (Attempt 1 slips -> learns -> Attempt 2 succeeds cleanly).

Run without any hardware or GPU server:
    python3 examples/02_closed_loop_vlm_tactile_sim.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from rebot_tactile import DualTactileReader, MockSEN0705Sensor, SimulatedB601Gripper, TactileGraspController
from rebot_vlm_tactile_grasp import (
    CandidateObject,
    GraspMemoryStore,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
)


def main() -> None:
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = GraspMemoryStore(Path(tmpdir) / "demo_memory.json", enabled=True)
        pipe = VLMTactileGraspPipeline(cfg, memory=mem)

        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        candidates = [
            CandidateObject(0, "paper coffee cup", 0.95, (100, 140, 210, 320), width_cm=7.0, height_cm=9.5),
            CandidateObject(1, "red block", 0.96, (340, 220, 440, 330), width_cm=5.0, height_cm=5.0),
        ]

        # Attempt 1: Paper cup unexpectedly half-full of coffee -> starts at fragile (510), slips on +2 cm test-lift,
        # automatically escalates to soft (1550), holds cleanly, and saves lesson to GraspMemoryStore!
        print("=== Attempt 1: Unseen opaque paper cup (actually filled with coffee!) ===")
        plan1 = pipe.plan_grasp(frame, "轻轻拿走那个纸杯", candidates=candidates)
        print(
            f"  VLM initial plan: preset={plan1.policy_plan.preset_name}, "
            f"target={plan1.grasp_config.target_force:.0f}, strategy={plan1.policy_plan.grasp_strategy}, "
            f"test_lift={plan1.test_lift_config.enabled}"
        )

        left = MockSEN0705Sensor("left", baseline_offset=0.0, noise_std=1.0)
        right = MockSEN0705Sensor("right", baseline_offset=0.0, noise_std=1.0)
        gripper = SimulatedB601Gripper(
            left_sensor=left,
            right_sensor=right,
            initial_position_mm=78.0,
            object_width_mm=44.0,
            object_stiffness_adc_per_mm=500.0,
            object_torque_nm_per_mm=0.2,
        )
        with DualTactileReader(left=left, right=right, sample_rate_hz=50.0) as reader:
            ctrl = TactileGraspController(reader, gripper, plan1.grasp_config)
            g1 = ctrl.grasp()

            def _lift_half_full_cup() -> bool:
                time.sleep(0.03)
                # Slips because cup actually contains liquid (needs > 900 ADC on V13.1 calibration)
                if reader.read_latest().total_force < 900.0:
                    gripper.inject_slip(cop_length_shift=0.85, force_scale=0.65)
                time.sleep(0.06)
                return True

            tl1 = ctrl.test_lift_and_adapt(_lift_half_full_cup, config=plan1.test_lift_config)
            entry = pipe.record_execution_outcome(plan1, g1, tl1)
            print(
                f"  Result: ok={tl1.success}, slipped={tl1.slipped}, escalations={tl1.escalations}, "
                f"final_preset={tl1.final_preset}, final_F={tl1.final_force:.0f}"
            )
            print(f"  Memory saved: {entry.target_name} ({entry.initial_preset} -> {entry.final_preset})")
            ctrl.release()

        # Attempt 2: Grasp the same cup again -> VLM + Policy immediately leverage tactile memory!
        print("\n=== Attempt 2: Same cup grasped again (with learned tactile memory!) ===")
        plan2 = pipe.plan_grasp(frame, "再拿一次那个纸杯", candidates=candidates)
        print(
            f"  VLM + Memory plan: preset={plan2.policy_plan.preset_name}, "
            f"target={plan2.grasp_config.target_force:.0f}, memory_applied={plan2.policy_plan.memory_applied}"
        )
        print(f"  Policy notes: {plan2.policy_plan.notes}")


if __name__ == "__main__":
    main()
