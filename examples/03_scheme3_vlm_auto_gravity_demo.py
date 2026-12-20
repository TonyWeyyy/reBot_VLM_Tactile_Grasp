#!/usr/bin/env python3
"""Example 03: Scheme 3 end-to-end demo (VLM GraspPrior + AUTO Probing + Arm-Torque Gravity Feedforward).

Showcases zero-hardware closed-loop collaboration between `rebot_vlm_tactile_grasp` and `rebot_tactile`:
  Case A: Empty thin-wall paper cup -> VLM GraspPrior + AUTO micro-probe detects buckling and keeps force gentle.
  Case B: Opaque heavy water bottle (hidden 600 g) -> AUTO probe + differential arm-torque weighing
          -> `apply_gravity_feedforward()` strengthens hold -> memory saves weighed mass -> Attempt 2 uses true mass prior.

Usage:
    python3 examples/03_scheme3_vlm_auto_gravity_demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from rebot_tactile import DualTactileReader, MockSEN0705Sensor, SimulatedB601Gripper, TactileGraspController
from rebot_vlm_tactile_grasp import (
    ArmGravityPayloadEstimator,
    CandidateObject,
    GraspMemoryStore,
    GravityFeedforwardConfig,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
)


class _FakeWeighingArm:
    """Minimal arm stub returning static joint state with exact J_z^T * W payload torque."""

    def __init__(self, jz: np.ndarray, payload_n: float = 0.0) -> None:
        self._q = np.array([0.0, -0.5, 0.8, -0.3, 0.2, 0.0], dtype=np.float64)
        self._jz = np.asarray(jz, dtype=np.float64)
        self._base_tau = np.array([0.0, 2.1, -1.3, 0.4, 0.1, 0.0], dtype=np.float64)
        self.payload_n = float(payload_n)

    def get_state(self, request_feedback: bool = False):
        del request_feedback
        tau = self._base_tau + self._jz * self.payload_n
        return self._q.copy(), np.zeros_like(self._q), tau


def _run_case(
    pipe: VLMTactileGraspPipeline,
    title: str,
    instruction: str,
    candidates: list[CandidateObject],
    *,
    stiffness: float,
    buckling_mm: float | None,
    true_payload_n: float,
) -> None:
    print(f"\n=== {title} ===")
    frame = np.full((360, 480, 3), 230, dtype=np.uint8)
    plan = pipe.plan_grasp(frame, instruction, candidates=candidates, stepless_auto=True)
    print(
        f"  [VLM Prior] target={plan.assessment.target_name} | "
        f"preset={plan.policy_plan.preset_name} (auto={plan.policy_plan.stepless_auto}) | "
        f"prior={plan.policy_plan.grasp_prior_summary}"
    )

    left = MockSEN0705Sensor("left", baseline_offset=10.0, noise_std=1.0)
    right = MockSEN0705Sensor("right", baseline_offset=10.0, noise_std=1.0)
    gripper = SimulatedB601Gripper(
        left_sensor=left,
        right_sensor=right,
        initial_position_mm=78.0,
        object_width_mm=44.0,
        object_stiffness_adc_per_mm=stiffness,
        buckling_compression_mm=buckling_mm,
        object_torque_nm_per_mm=0.18,
    )
    jz = np.array([0.0, 0.28, 0.18, 0.06, 0.0, 0.0], dtype=np.float64)
    arm = _FakeWeighingArm(jz, payload_n=0.0)
    estimator = ArmGravityPayloadEstimator(
        GravityFeedforwardConfig(enabled=True, safety_factor=1.4, sample_count=4, sample_interval_s=0.0),
        jacobian_fn=lambda q: jz,
        gravity_fn=lambda q: np.zeros(6, dtype=np.float64),
    )

    with DualTactileReader(left=left, right=right, sample_rate_hz=80.0) as reader:
        ctrl = TactileGraspController(reader, gripper, plan.grasp_config)
        g_res = ctrl.grasp(prior=plan.grasp_prior)
        pr = g_res.probe_result
        print(
            f"  [AUTO Grasp] ok={g_res.success} | F={g_res.final_force:.0f} | peak={g_res.peak_taxel:.0f} | "
            f"firm={pr.firmness_score if pr else None:.2f} | buckled={pr.buckling_detected if pr else False}"
        )

        # Differential weighing across pre-lift -> post-lift static pose
        baseline = estimator.capture_baseline(arm, n_joints=6)
        arm.payload_n = true_payload_n
        est = estimator.estimate_lifted_payload(arm, baseline, n_joints=6)
        mu = plan.grasp_prior.friction_mu_hint if plan.grasp_prior else 0.55
        if est.valid:
            new_target = ctrl.apply_gravity_feedforward(est.estimated_weight_n, friction_mu=mu, safety_factor=1.4)
            print(
                f"  [GravityFF] W_hat={est.estimated_weight_n:.2f}N ({est.estimated_mass_kg*1000:.0f}g, mu={mu:.2f}) "
                f"-> target_F={new_target:.0f}, F_now={reader.read_latest().total_force:.0f}"
            )
        else:
            print(f"  [GravityFF] Ignored ({est.reason}, W_hat={est.estimated_weight_n:.2f}N)")

        entry = pipe.record_execution_outcome(
            plan,
            g_res,
            measured_weight_n=est.estimated_weight_n if est.valid else None,
        )
        print(
            f"  [Memory Saved] {entry.target_name}: F={entry.final_force:.0f}, "
            f"weight_n={entry.measured_weight_n}, buckled={entry.buckling_detected}, firm={entry.firmness_score}"
        )
        ctrl.release()


def main() -> None:
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.policy.stepless_auto_mode = True
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = GraspMemoryStore(Path(tmpdir) / "scheme3_memory.json", enabled=True)
        pipe = VLMTactileGraspPipeline(cfg, memory=mem)
        candidates = [
            CandidateObject(0, "paper coffee cup", 0.95, (80, 140, 200, 320), width_cm=7.0, height_cm=9.5),
            CandidateObject(1, "water bottle", 0.94, (280, 90, 390, 330), width_cm=6.8, height_cm=21.0),
        ]

        _run_case(
            pipe,
            "Case A: Empty thin-wall paper cup (buckling protection, ~10 g)",
            "用无极自动感知模式轻轻拿走纸杯",
            candidates,
            stiffness=420.0,
            buckling_mm=1.1,
            true_payload_n=0.10,
        )
        _run_case(
            pipe,
            "Case B1: Opaque heavy water bottle (hidden 600 g ≈ 5.88 N)",
            "抓取那个水瓶",
            candidates,
            stiffness=1500.0,
            buckling_mm=None,
            true_payload_n=5.88,
        )
        _run_case(
            pipe,
            "Case B2: Same water bottle on repeat grasp (memory supplies true 600 g prior!)",
            "再抓一次那个水瓶",
            candidates,
            stiffness=1500.0,
            buckling_mm=None,
            true_payload_n=5.88,
        )


if __name__ == "__main__":
    main()
