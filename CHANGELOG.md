# Changelog

All notable changes to `rebot-vlm-tactile-grasp` are documented in this file.

## [Unreleased]

### Added
- **Scheme 3 — VLM `GraspPrior` Fusion, Stepless `AUTO` Mode & Arm-Torque Gravity Feedforward**:
  - Added [`gravity_feedforward.py`](src/rebot_vlm_tactile_grasp/gravity_feedforward.py) (`GravityFeedforwardConfig`, `ArmTorqueSnapshot`, `ArmPayloadEstimate`, `estimate_weight_from_torque_delta`, `ArmGravityPayloadEstimator`) using Pinocchio `LOCAL_WORLD_ALIGNED` Z-row Jacobian differential weighing (verified against `RebotArmEndPose._loop_cb` positive gravity-compensation sign convention) with deadband/singularity guards and graceful fallback when Pinocchio is absent.
  - Extended [`PolicyConfig`](src/rebot_vlm_tactile_grasp/config.py) and [`configs/vlm_grasp.yaml`](configs/vlm_grasp.yaml) with `stepless_auto_mode: false` (backward-compatible default), `gravity_feedforward_*`, and `auto_grasp_overrides`; documented `80–100 Hz` polling & `auto_grasp: {}` in [`configs/robot_hardware.yaml`](configs/robot_hardware.yaml).
  - Added `ForcePolicyMapper.build_grasp_prior()` and `stepless_auto` support in `build_plan()` / `VLMTactileGraspPipeline.plan_grasp()` / `plan_chat_turn()` (also auto-triggered by `"无极"` / `"自动感知"` / `"stepless"` phrasing). Uncertain fragile opaque containers omit visual mass prior until lifted and weighed.
  - Extended [`GraspMemoryEntry`](src/rebot_vlm_tactile_grasp/schemas.py) and VLM [`prompts.py`](src/rebot_vlm_tactile_grasp/prompts.py) with `measured_weight_n`, `buckling_detected`, and `firmness_score` feedback (backward-compatible with existing JSON memories).
  - Wired single-shot `_pending_grasp_prior` forwarding, `[AUTO PROBE]` logging, and pre/post-lift differential weighing + `apply_gravity_feedforward()` into [`robot_session.py`](src/rebot_vlm_tactile_grasp/robot_runtime/core/robot_session.py), [`scripts/run_vlm_grasp.py`](scripts/run_vlm_grasp.py), and [`web/robot_hub.py`](src/rebot_vlm_tactile_grasp/web/robot_hub.py).
  - Added Web Console **`AUTO`** pill button, approval card `AUTO 无极探针` tag, `/api/state` `tactile.stepless_auto` / `tactile.probe` / `tactile.payload_estimate` telemetry, and memory modal weight/buckling badges.
  - Added CLI flags `--stepless-auto` (`analyze`, `demo`, `run_vlm_grasp.py`) and `--simulate-weight-n` (`demo`), plus [`examples/03_scheme3_vlm_auto_gravity_demo.py`](examples/03_scheme3_vlm_auto_gravity_demo.py) and [`tests/test_scheme3_prior_and_gravity_feedforward.py`](tests/test_scheme3_prior_and_gravity_feedforward.py) (`30 passed` total).

## [2.0.1] - 2026-12-18

### Changed
- **Synced V13.1 + CH343P Physical Gripper Calibration (`2026-12-18`)**:
  - Updated [`configs/robot_hardware.yaml`](configs/robot_hardware.yaml) finger balance gains to `left_gain: 0.8561`, `right_gain: 1.1681` (reducing contact balance from `+0.155` to `-0.003`).
  - Synced 6-level `preset_profiles` (`320 / 510 / 1550 / 4710 / 6920 / 10160` target forces, `350 / 520 / 870 / 1460 / 1600 / 1760` peak taxel ceilings, `610 / 970 / 3260 / 11780 / 14530 / 19310` hold caps) to match `rebot-tactile` V13.1 hardware calibration.
  - Raised VLM policy hard safety ceilings in [`configs/vlm_grasp.yaml`](configs/vlm_grasp.yaml) & [`PolicyConfig`](src/rebot_vlm_tactile_grasp/config.py) to `hard_max_target_force: 12500.0` and `hard_max_peak_taxel: 1850.0` so calibrated `heavy` / `firm` presets are never prematurely clipped.
  - Updated VLM system prompts ([`prompts.py`](src/rebot_vlm_tactile_grasp/prompts.py)), Web Console mock telemetry ([`robot_hub.py`](src/rebot_vlm_tactile_grasp/web/robot_hub.py)), README, example demo, and unit tests.

## [2.0.0] - 2026-12-13

### Added
- **Native WCH CH343P (`1a86:55d3`, `/dev/ttyACM*`) & V13.1 Stealth-Slim Tactile Hardware Adaptation**:
  - Upgraded dependency floor to `rebot-tactile>=2.0.0` (with full backward compatibility for legacy CP2102 `/dev/ttyUSB*`, CH9102, CH340, and FTDI USB-TTL adapters).
  - Added [`rebot_vlm_tactile_grasp.tactile_hardware`](src/rebot_vlm_tactile_grasp/tactile_hardware.py) (`inspect_tactile_port`, `resolve_tactile_ports`, `summarize_tactile_hardware`) wrapping `rebot_tactile.ports` with safe camera-CDC filtering and deterministic CH343P-first port auto-discovery when `/dev/tactile_left` or `/dev/tactile_right` symlinks are absent.
  - Added `tactile.auto_discover_ports: true` and CH343P `udev-rules` (`ModemManager`-safe) documentation to [`configs/robot_hardware.yaml`](configs/robot_hardware.yaml); verified V13.1 Stealth-Slim `sensor_pad_offset_m = 0.0171 m` drop-in mechanical parity with URDF `gripper_end`.
- **CLI & Web Console Hardware Telemetry**:
  - Enhanced `rebot-vlm-grasp check` with `--probe-tactile` and `--hardware-config` to inspect both VLM endpoints and live CH343P/CP2102 dual-finger SEN0705 firmware/serial bindings, plus `rebot-vlm-grasp --version`.
  - Upgraded `RobotSession` startup logs, Web Console `/api/state` (`version`, `tactile.hardware`), Tactile Heatmap MJPEG header (`[CH343P]`), and Web UI topbar/tactile hardware badge with hover tooltips showing resolved `/dev/ttyACM*` devices and factory serial numbers.
- **Tests & Documentation**:
  - Added unit tests for CH343P port inspection, symlink resolution, camera-port filtering, auto-discovery fallback, Web Console `tactile.hardware` telemetry, and `v2.0.0` CLI diagnostics.
  - Updated `README.md` and `docs/WEB_CONSOLE_GUIDE.md` with CH343P 5-pin wiring notes and `ModemManager`-safe udev setup.

## [0.2.0] - 2026-12-04

### Added
- Standalone architecture with vendored `robot_runtime` (`core/`, `drivers/`, `utils/`) and zero duplicated model weights (~1.5 MB repository footprint).
- Interactive 5-panel `reBot VLM Tactile Studio` Web Console (`rebot-vlm-web` / `scripts/run_vlm_web.py`): live RGB, Turbo Depth, Dual 4×8 Tactile Heatmap, 6-DoF Pose/Gripper telemetry, and headless live AnyGrasp 3D Point Cloud + Top-20 candidate gripper MJPEG stream with 3D orbit controls.
- Multi-turn conversational VLM control (`chat`, `grasp`, `pick_and_place`, `place`, `release`, `move_ready`, `safe_home`) across Local Qwen3-VL-32B-AWQ, DashScope, Gemini (`google-genai` Interactions API), and Mock backends.
- Anti-ratchet bounded memory in `ForcePolicyMapper`, CN↔EN container matching, smart cup-rim placement clearance, in-page confirmation/toast UX, and one-click `Safe-Home` & graceful shutdown.

## [0.1.0] - 2026-12-03

### Added
- Initial VLM-guided physical-property reasoning + 6-level `rebot_tactile` closed-loop grasping pipeline (`scripts/run_vlm_grasp.py`).
