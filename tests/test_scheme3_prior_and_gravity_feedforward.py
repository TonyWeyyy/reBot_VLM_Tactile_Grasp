"""Unit & integration tests for Scheme 3: VLM GraspPrior, stepless AUTO mode, and gravity feedforward."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rebot_tactile import DualTactileReader, MockSEN0705Sensor, SimulatedB601Gripper, TactileGraspController
from rebot_vlm_tactile_grasp import (
    ArmGravityPayloadEstimator,
    CandidateObject,
    ForcePolicyMapper,
    GraspMemoryEntry,
    GraspMemoryStore,
    GravityFeedforwardConfig,
    PhysicalGraspAssessment,
    PolicyConfig,
    VLMGraspConfig,
    VLMTactileGraspPipeline,
    estimate_weight_from_torque_delta,
)
from rebot_vlm_tactile_grasp.cli import main as cli_main
from rebot_vlm_tactile_grasp.robot_runtime.core.robot_session import execute_grasp_sequence
from rebot_vlm_tactile_grasp.web.robot_hub import RobotHub


def test_build_grasp_prior_maps_vlm_and_blends_memory():
    mapper = ForcePolicyMapper(PolicyConfig())
    uncertain_cup = PhysicalGraspAssessment(
        target_name="opaque paper cup",
        material="thin paper",
        fragility_score=4,
        estimated_stiffness="soft",
        surface_friction="slippery",
        estimated_weight_g=120.0,
        contents_uncertain=True,
        recommended_preset="fragile",
    )
    # Without memory: uncertain fragile cup omits estimated_mass_kg to avoid over-squeezing before lift
    prior0 = mapper.build_grasp_prior(uncertain_cup)
    assert abs(prior0.fragility - 0.75) < 1e-6
    assert prior0.friction_mu_hint == 0.35
    assert prior0.estimated_mass_kg is None
    assert prior0.approach_speed_scale == 0.75
    assert prior0.max_peak_taxel_hint == 520.0

    # With memory carrying weighed mass & measured stiffness: prior adopts real physics
    mem = GraspMemoryEntry(
        timestamp="2026-12-20 22:00:00",
        object_key="opaque paper cup",
        target_name="opaque paper cup",
        material="thin paper",
        initial_preset="auto",
        final_preset="auto",
        grasp_strategy="upright_side_grasp",
        success=True,
        final_force=680.0,
        peak_taxel=210.0,
        measured_stiffness_adc_per_mm=500.0,
        measured_weight_n=2.941995,  # 0.30 kg
        buckling_detected=False,
    )
    prior1 = mapper.build_grasp_prior(uncertain_cup, memory_match=mem, use_memory_bias=True)
    assert abs(prior1.estimated_mass_kg - 0.30) < 1e-3
    assert abs(prior1.stiffness_hint - (0.35 * 360.0 + 0.65 * 500.0)) < 1e-3
    assert prior1.target_force_hint == 680.0

    # When past grasp buckled, target_force_hint is withheld so PROBING stays gentle
    buckled_mem = GraspMemoryEntry(
        timestamp="2026-12-20 22:01:00",
        object_key="opaque paper cup",
        target_name="opaque paper cup",
        material="thin paper",
        initial_preset="auto",
        final_preset="auto",
        grasp_strategy="upright_side_grasp",
        success=True,
        final_force=550.0,
        peak_taxel=180.0,
        buckling_detected=True,
    )
    prior2 = mapper.build_grasp_prior(uncertain_cup, memory_match=buckled_mem, use_memory_bias=True)
    assert prior2.target_force_hint is None


def test_policy_mapper_stepless_auto_mode_and_hardware_clamps():
    cfg = PolicyConfig(
        stepless_auto_mode=True,
        hard_max_peak_taxel=900.0,
        hard_max_torque_nm=3.2,
        auto_grasp_overrides={"dwell_s": 0.04},
    )
    mapper = ForcePolicyMapper(cfg)
    fragile = PhysicalGraspAssessment(
        target_name="strawberry",
        material="soft fruit",
        fragility_score=5,
        estimated_stiffness="very_soft",
        surface_friction="normal",
        estimated_weight_g=20.0,
        contents_uncertain=False,
        recommended_preset="firm",  # Intentional bad VLM hint
    )
    plan, gcfg, tl_cfg = mapper.build_plan(fragile)
    assert plan.preset_name == "auto"
    assert plan.stepless_auto is True
    assert gcfg.auto_mode is True
    assert gcfg.stepless_slip_servo is True
    assert tl_cfg.live_servo_during_lift is True
    assert gcfg.auto_config.dwell_s == 0.04
    assert gcfg.max_peak_taxel <= 350.0  # Fragility=5 hint clamps even below hard_max_peak_taxel=900
    assert gcfg.max_torque_nm <= 3.2


def test_arm_gravity_payload_estimator_jacobian_and_deadband():
    jz = np.array([0.0, 0.30, 0.20, 0.05, 0.0, 0.0], dtype=np.float64)
    true_w = 4.90  # ~500 g
    dtau = jz * true_w
    est = estimate_weight_from_torque_delta(dtau, jz, min_weight_n=0.25)
    assert est.valid is True
    assert abs(est.estimated_weight_n - true_w) < 1e-6
    assert abs(est.estimated_mass_kg - true_w / 9.80665) < 1e-6

    # Empty cup / sensor noise below deadband -> ignored
    noise_est = estimate_weight_from_torque_delta(jz * 0.08, jz, min_weight_n=0.25)
    assert noise_est.valid is False

    # Singular / vertical Jacobian_z -> rejected safely
    sing_est = estimate_weight_from_torque_delta(dtau, np.zeros(6), min_jacobian_z_norm=0.05)
    assert sing_est.valid is False

    # Full ArmGravityPayloadEstimator with gravity delta compensation
    class _StubArm:
        def __init__(self, q, tau):
            self.q = np.asarray(q, dtype=np.float64)
            self.tau = np.asarray(tau, dtype=np.float64)

        def get_state(self, request_feedback: bool = False):
            return self.q.copy(), np.zeros_like(self.q), self.tau.copy()

    q0 = np.array([0.0, -0.4, 0.6, -0.2, 0.0, 0.0])
    q1 = np.array([0.0, -0.35, 0.55, -0.2, 0.0, 0.0])
    g_fn = lambda q: np.array([0.0, 2.0 + 0.5 * q[1], -1.0 + 0.3 * q[2], 0.0, 0.0, 0.0])
    arm = _StubArm(q0, g_fn(q0))
    estimator = ArmGravityPayloadEstimator(
        GravityFeedforwardConfig(enabled=True, sample_count=3, sample_interval_s=0.0),
        jacobian_fn=lambda q: jz,
        gravity_fn=g_fn,
    )
    baseline = estimator.capture_baseline(arm, n_joints=6)
    arm.q = q1
    arm.tau = g_fn(q1) + jz * 3.50
    res = estimator.estimate_lifted_payload(arm, baseline, n_joints=6)
    assert res.valid is True
    assert abs(res.estimated_weight_n - 3.50) < 1e-6


def test_scheme3_end_to_end_auto_prior_gravity_feedforward_and_memory_reuse(tmp_path: Path):
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.policy.stepless_auto_mode = True
    mem = GraspMemoryStore(tmp_path / "s3_mem.json", enabled=True)
    pipe = VLMTactileGraspPipeline(cfg, memory=mem)

    frame = np.full((320, 480, 3), 220, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "water bottle", 0.95, (140, 80, 240, 300), width_cm=6.8, height_cm=21.0),
    ]
    plan1 = pipe.plan_grasp(frame, "用无极自动感知模式抓取水瓶", candidates=candidates)
    assert plan1.policy_plan.stepless_auto is True
    assert plan1.grasp_prior is not None

    left = MockSEN0705Sensor("left", baseline_offset=0.0, noise_std=0.0)
    right = MockSEN0705Sensor("right", baseline_offset=0.0, noise_std=0.0)
    gripper = SimulatedB601Gripper(
        left_sensor=left,
        right_sensor=right,
        initial_position_mm=78.0,
        object_width_mm=44.0,
        object_stiffness_adc_per_mm=1400.0,
        object_torque_nm_per_mm=0.2,
    )
    plan1.grasp_config.auto_tare = False

    with DualTactileReader(left=left, right=right, sample_rate_hz=80.0) as reader:
        ctrl = TactileGraspController(reader, gripper, plan1.grasp_config)
        g_res = ctrl.grasp(prior=plan1.grasp_prior)
        assert g_res.success is True
        assert g_res.probe_result is not None
        f_before = g_res.final_force

        new_target = ctrl.apply_gravity_feedforward(
            5.88,
            friction_mu=plan1.grasp_prior.friction_mu_hint,
            safety_factor=1.4,
        )
        assert new_target > f_before
        entry = pipe.record_execution_outcome(plan1, g_res, measured_weight_n=5.88)
        assert entry is not None
        assert abs(entry.measured_weight_n - 5.88) < 1e-6

    # Second grasp immediately receives weighed mass in GraspPrior
    plan2 = pipe.plan_grasp(frame, "再抓一次水瓶", candidates=candidates)
    assert plan2.grasp_prior is not None
    assert abs(plan2.grasp_prior.estimated_mass_kg - (5.88 / 9.80665)) < 1e-3


def test_execute_grasp_sequence_forwards_prior_and_runs_gravity_feedforward():
    captured: dict = {}

    class _FakeController:
        def move_to_traj(self, *args, **kwargs):
            return True

    class _FakeArm:
        def __init__(self):
            self.lifted = False

        def get_state(self, request_feedback: bool = False):
            q = np.zeros(6, dtype=np.float64)
            jz = np.array([0.0, 0.30, 0.20, 0.0, 0.0, 0.0], dtype=np.float64)
            tau = jz * (4.0 if self.lifted else 0.0)
            return q, np.zeros(6), tau

    arm = _FakeArm()
    ctrl_arm = _FakeController()

    class _FakeDriver:
        def __init__(self):
            self.tactile_active = True
            self.test_lift_config = SimpleNamespace(enabled=True, lift_distance_m=0.02, lift_duration_s=0.0)
            self._pending_grasp_prior = SimpleNamespace(friction_mu_hint=0.50)
            self._pending_friction_mu = 0.50
            self._gravity_ff_config = GravityFeedforwardConfig(enabled=True, sample_count=2, sample_interval_s=0.0)
            self.last_grasp_result = None
            self.last_payload_estimate = None

        def open_gripper(self):
            pass

        def grasp(self, prior=None):
            captured["prior"] = prior
            return True

        def run_test_lift(self, lift_fn, lower_fn=None, on_escalate=None):
            arm.lifted = True
            lift_fn()
            return SimpleNamespace(
                success=True,
                slipped=False,
                escalations=0,
                final_preset="auto",
                final_force=2200.0,
                reason="ok",
            )

        def apply_gravity_feedforward(self, weight_n, *, friction_mu=0.55, safety_factor=1.4, tighten_timeout_s=1.0):
            captured["ff_weight_n"] = weight_n
            captured["ff_mu"] = friction_mu
            return 3500.0

        def is_holding(self):
            return True

    drv = _FakeDriver()
    # Patch estimator via direct test call on _maybe_run_test_lift for deterministic Jacobian
    from rebot_vlm_tactile_grasp.robot_runtime.core.robot_session import _maybe_run_test_lift

    est = ArmGravityPayloadEstimator(
        drv._gravity_ff_config,
        jacobian_fn=lambda q: np.array([0.0, 0.30, 0.20, 0.0, 0.0, 0.0]),
        gravity_fn=lambda q: np.zeros(6),
    )
    ok_seq = execute_grasp_sequence(
        ctrl_arm,
        drv,
        (0.3, 0.0, 0.1, 0.0, 0.7, 0.0),
        (0.3, 0.0, 0.18, 0.0, 0.7, 0.0),
        (0.3, 0.0, 0.22, 0.0, 0.7, 0.0),
        {"x": 0.3, "y": 0.0, "z": 0.3, "roll": 0.0, "pitch": 0.7, "yaw": 0.0, "duration": 0.0},
        motion_cfg={"pregrasp_duration_s": 0.0, "grasp_duration_s": 0.0, "retreat_duration_s": 0.0, "ready_duration_s": 0.0},
        arm=arm,
        n_joints=6,
    )
    assert ok_seq is True
    assert captured["prior"] is not None
    assert drv._pending_grasp_prior is None  # Consumed once

    arm.lifted = False
    ok_tl = _maybe_run_test_lift(
        ctrl_arm,
        drv,
        (0.3, 0.0, 0.1, 0.0, 0.7, 0.0),
        (0.3, 0.0, 0.22, 0.0, 0.7, 0.0),
        arm=arm,
        n_joints=6,
        gravity_estimator=est,
    )
    assert ok_tl is True
    assert abs(captured["ff_weight_n"] - 4.0) < 1e-6
    assert abs(captured["ff_mu"] - 0.50) < 1e-6
    assert drv.last_payload_estimate.applied_target_force == 3500.0


def test_web_console_auto_preset_and_cli_stepless_demo(tmp_path: Path, capsys):
    import yaml

    cfg_src = Path(__file__).resolve().parents[1] / "configs" / "vlm_grasp.yaml"
    raw = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    raw["memory"]["path"] = str(tmp_path / "cli_s3_mem.json")
    tmp_cfg = tmp_path / "vlm_grasp.yaml"
    tmp_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    rc = cli_main(
        [
            "--config",
            str(tmp_cfg),
            "demo",
            "--backend",
            "mock",
            "--instruction",
            "抓取水瓶",
            "--stepless-auto",
            "--simulate-weight-n",
            "4.5",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "auto=True" in out
    assert "[AUTO PROBE]" in out
    assert "[GravityFF]" in out

    # Web Console AUTO preset toggle
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.memory.path = str(tmp_path / "web_s3_mem.json")
    hub = RobotHub(cfg, mock_hardware=True)
    hub.start()
    try:
        res = hub.update_settings(preset="auto")
        assert res["preset"] == "auto"
        assert res["stepless_auto"] is True
        state = hub.get_public_state()
        assert state["tactile"]["stepless_auto"] is True
    finally:
        hub.shutdown()
