"""Arm-torque differential gravity payload estimator for Scheme 3 feedforward grip control.

Sign convention verified against `reBotArm_control_py.controllers.RebotArmEndPose._loop_cb`:
the arm controller feeds ``compute_generalized_gravity(model, q, data)`` directly with a
positive sign to the arm motors. Therefore, holding a downward payload ``W`` at static pose
``q_1`` relative to pre-lift contact pose ``q_0`` satisfies::

    delta_tau_payload = (tau_1 - tau_0) - (g(q_1) - g(q_0)) = J_z^T * W

yielding the least-squares payload weight estimate (Newtons)::

    W_hat = (J_z . delta_tau_payload) / ||J_z||_2^2

where ``J_z = J_{LOCAL_WORLD_ALIGNED}[2, :n]`` is the vertical Z row of the end-effector
linear Jacobian.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

GRAVITY_M_S2 = 9.80665


@dataclass
class GravityFeedforwardConfig:
    """Parameters controlling arm-torque differential weighing & grip feedforward."""

    enabled: bool = True
    safety_factor: float = 1.4
    min_weight_n: float = 0.25         # ~25 g noise floor (ignores empty cups & sensor noise)
    max_weight_n: float = 25.0         # Sanity clamp for B601-RS rated payload
    sample_count: int = 8
    sample_interval_s: float = 0.015
    min_jacobian_z_norm: float = 0.05
    tighten_timeout_s: float = 1.0


@dataclass(frozen=True)
class ArmTorqueSnapshot:
    """Static averaged joint configuration and motor torque snapshot."""

    q_rad: Tuple[float, ...]
    tau_nm: Tuple[float, ...]
    gravity_nm: Optional[Tuple[float, ...]] = None
    timestamp: float = 0.0


@dataclass(frozen=True)
class ArmPayloadEstimate:
    """Estimated payload weight inferred from differential arm joint torques."""

    estimated_weight_n: float
    estimated_mass_kg: float
    delta_tau_nm: Tuple[float, ...]
    jacobian_z_norm: float
    method: str = "unavailable"        # "pinocchio_jacobian" | "direct_jacobian" | "unavailable"
    valid: bool = False
    applied_target_force: Optional[float] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_weight_n": round(float(self.estimated_weight_n), 3),
            "estimated_mass_kg": round(float(self.estimated_mass_kg), 4),
            "jacobian_z_norm": round(float(self.jacobian_z_norm), 4),
            "method": self.method,
            "valid": bool(self.valid),
            "applied_target_force": (
                round(float(self.applied_target_force), 1)
                if self.applied_target_force is not None
                else None
            ),
            "reason": self.reason,
        }


def estimate_weight_from_torque_delta(
    delta_tau: Sequence[float],
    jacobian_z: Sequence[float],
    *,
    min_jacobian_z_norm: float = 0.05,
    min_weight_n: float = 0.25,
    max_weight_n: float = 25.0,
    method: str = "direct_jacobian",
) -> ArmPayloadEstimate:
    """Pure-NumPy least-squares payload weight estimation from ``J_z`` and ``delta_tau``."""
    dtau = np.asarray(delta_tau, dtype=np.float64).ravel()
    jz = np.asarray(jacobian_z, dtype=np.float64).ravel()
    n = min(dtau.size, jz.size)
    if n == 0:
        return ArmPayloadEstimate(
            estimated_weight_n=0.0,
            estimated_mass_kg=0.0,
            delta_tau_nm=(),
            jacobian_z_norm=0.0,
            method="unavailable",
            valid=False,
            reason="Empty torque or Jacobian vector",
        )
    dtau = dtau[:n]
    jz = jz[:n]
    dtau_tuple = tuple(float(v) for v in dtau)

    if not (np.isfinite(dtau).all() and np.isfinite(jz).all()):
        return ArmPayloadEstimate(
            estimated_weight_n=0.0,
            estimated_mass_kg=0.0,
            delta_tau_nm=dtau_tuple,
            jacobian_z_norm=0.0,
            method=method,
            valid=False,
            reason="Non-finite torque or Jacobian values",
        )

    j_norm_sq = float(np.dot(jz, jz))
    j_norm = math.sqrt(max(0.0, j_norm_sq))
    if j_norm < float(min_jacobian_z_norm):
        return ArmPayloadEstimate(
            estimated_weight_n=0.0,
            estimated_mass_kg=0.0,
            delta_tau_nm=dtau_tuple,
            jacobian_z_norm=j_norm,
            method=method,
            valid=False,
            reason="Singular/vertical Jacobian_z norm too small",
        )

    raw_w = float(np.dot(jz, dtau) / j_norm_sq)
    if not math.isfinite(raw_w) or raw_w < float(min_weight_n):
        clamped_w = max(0.0, raw_w) if math.isfinite(raw_w) else 0.0
        return ArmPayloadEstimate(
            estimated_weight_n=clamped_w,
            estimated_mass_kg=clamped_w / GRAVITY_M_S2,
            delta_tau_nm=dtau_tuple,
            jacobian_z_norm=j_norm,
            method=method,
            valid=False,
            reason="Below deadband / negligible payload",
        )

    w = min(float(max_weight_n), raw_w)
    return ArmPayloadEstimate(
        estimated_weight_n=w,
        estimated_mass_kg=w / GRAVITY_M_S2,
        delta_tau_nm=dtau_tuple,
        jacobian_z_norm=j_norm,
        method=method,
        valid=True,
        reason="ok",
    )


class ArmGravityPayloadEstimator:
    """Differential arm-torque payload estimator compatible with Pinocchio or injected Jacobians."""

    def __init__(
        self,
        config: Optional[GravityFeedforwardConfig] = None,
        *,
        model: Any = None,
        data: Any = None,
        end_frame_id: Optional[int] = None,
        jacobian_fn: Optional[Callable[[np.ndarray], Sequence[float]]] = None,
        gravity_fn: Optional[Callable[[np.ndarray], Sequence[float]]] = None,
    ) -> None:
        self.config = config or GravityFeedforwardConfig()
        self._model = model
        self._data = data
        self._end_frame_id = end_frame_id
        self._jacobian_fn = jacobian_fn
        self._gravity_fn = gravity_fn
        self._pin_module: Any = None
        self._pad_q_fn: Any = None
        self._compute_gravity_fn: Any = None
        self._pin_init_attempted = False

    def _ensure_pinocchio(self, controller: Any = None) -> bool:
        """Lazily attach Pinocchio model/data from `controller` or `reBotArm_control_py`."""
        if self._model is not None and self._pin_module is not None and self._end_frame_id is not None:
            return True

        if controller is not None:
            if self._model is None:
                self._model = getattr(controller, "_model", None)
            if self._data is None:
                self._data = getattr(controller, "_data", None)
            if self._end_frame_id is None:
                self._end_frame_id = getattr(controller, "_end_frame_id", None)

        if self._pin_init_attempted and self._model is None:
            return False
        self._pin_init_attempted = True

        try:
            import pinocchio as pin  # type: ignore[import-not-found]

            self._pin_module = pin
            if self._model is None:
                from reBotArm_control_py.kinematics import (
                    get_end_effector_frame_id,
                    load_robot_model,
                    pad_q_for_model,
                )

                self._model = load_robot_model()
                self._end_frame_id = get_end_effector_frame_id(self._model)
                self._pad_q_fn = pad_q_for_model
            else:
                try:
                    from reBotArm_control_py.kinematics import get_end_effector_frame_id, pad_q_for_model

                    if self._end_frame_id is None:
                        self._end_frame_id = get_end_effector_frame_id(self._model)
                    self._pad_q_fn = pad_q_for_model
                except Exception:
                    pass

            if self._data is None and self._model is not None:
                self._data = self._model.createData()

            if self._gravity_fn is None:
                try:
                    from reBotArm_control_py.dynamics import compute_generalized_gravity

                    self._compute_gravity_fn = compute_generalized_gravity
                except Exception:
                    self._compute_gravity_fn = None

            return self._model is not None and self._data is not None and self._end_frame_id is not None
        except Exception:
            return False

    def _pad_q(self, q: np.ndarray, n: int) -> np.ndarray:
        if self._pad_q_fn is not None and self._model is not None:
            return np.asarray(self._pad_q_fn(self._model, q, n), dtype=np.float64)
        nq = int(getattr(self._model, "nq", n))
        out = np.zeros(nq, dtype=np.float64)
        k = min(nq, q.size, n)
        out[:k] = q[:k]
        return out

    def _compute_gravity(self, q: np.ndarray, n: int, controller: Any = None) -> Optional[np.ndarray]:
        if self._gravity_fn is not None:
            g = np.asarray(self._gravity_fn(q), dtype=np.float64).ravel()
            return g[:n] if g.size >= n else None
        if not self._ensure_pinocchio(controller):
            return None
        try:
            q_pad = self._pad_q(q, n)
            if self._compute_gravity_fn is not None:
                g_full = np.asarray(self._compute_gravity_fn(self._model, q_pad, self._data), dtype=np.float64)
            else:
                g_full = np.asarray(
                    self._pin_module.computeGeneralizedGravity(self._model, self._data, q_pad),
                    dtype=np.float64,
                )
            return g_full[:n]
        except Exception:
            return None

    def _compute_jacobian_z(self, q: np.ndarray, n: int, controller: Any = None) -> Tuple[Optional[np.ndarray], str]:
        if self._jacobian_fn is not None:
            jz = np.asarray(self._jacobian_fn(q), dtype=np.float64).ravel()
            if jz.size >= n:
                return jz[:n], "direct_jacobian"
            return None, "unavailable"
        if not self._ensure_pinocchio(controller):
            return None, "unavailable"
        try:
            pin = self._pin_module
            q_pad = self._pad_q(q, n)
            J = pin.computeFrameJacobian(
                self._model,
                self._data,
                q_pad,
                int(self._end_frame_id),
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            return np.asarray(J[2, :n], dtype=np.float64), "pinocchio_jacobian"
        except Exception:
            return None, "unavailable"

    def _sample_arm_state(self, arm: Any, n_joints: Optional[int] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if arm is None or not hasattr(arm, "get_state"):
            return None
        count = max(1, int(self.config.sample_count))
        interval = max(0.0, float(self.config.sample_interval_s))
        qs = []
        taus = []
        for idx in range(count):
            try:
                st = arm.get_state(request_feedback=False)
            except TypeError:
                st = arm.get_state()
            except Exception:
                continue
            if st is None or len(st) < 3:
                continue
            q_arr = np.asarray(st[0], dtype=np.float64).ravel()
            tau_arr = np.asarray(st[2], dtype=np.float64).ravel()
            if q_arr.size == 0 or tau_arr.size == 0:
                continue
            n = int(n_joints) if n_joints is not None else min(q_arr.size, tau_arr.size)
            n = min(n, q_arr.size, tau_arr.size)
            qs.append(q_arr[:n])
            taus.append(tau_arr[:n])
            if count > 1 and idx < count - 1 and interval > 0.0:
                time.sleep(interval)
        if not qs:
            return None
        return np.mean(np.stack(qs, axis=0), axis=0), np.mean(np.stack(taus, axis=0), axis=0)

    def capture_baseline(
        self,
        arm: Any,
        n_joints: Optional[int] = None,
        *,
        controller: Any = None,
    ) -> Optional[ArmTorqueSnapshot]:
        """Capture pre-lift static joint angles, torques, and gravity model torque baseline."""
        sampled = self._sample_arm_state(arm, n_joints=n_joints)
        if sampled is None:
            return None
        q0, tau0 = sampled
        n = q0.size
        g0 = self._compute_gravity(q0, n, controller=controller)
        return ArmTorqueSnapshot(
            q_rad=tuple(float(v) for v in q0),
            tau_nm=tuple(float(v) for v in tau0),
            gravity_nm=tuple(float(v) for v in g0) if g0 is not None else None,
            timestamp=time.monotonic(),
        )

    def estimate_lifted_payload(
        self,
        arm: Any,
        baseline: Optional[ArmTorqueSnapshot],
        n_joints: Optional[int] = None,
        *,
        controller: Any = None,
    ) -> ArmPayloadEstimate:
        """Estimate lifted object weight (N) from post-lift torque delta vs `baseline`."""
        if baseline is None:
            return ArmPayloadEstimate(
                estimated_weight_n=0.0,
                estimated_mass_kg=0.0,
                delta_tau_nm=(),
                jacobian_z_norm=0.0,
                method="unavailable",
                valid=False,
                reason="Missing pre-lift torque baseline",
            )
        sampled = self._sample_arm_state(arm, n_joints=n_joints or len(baseline.q_rad))
        if sampled is None:
            return ArmPayloadEstimate(
                estimated_weight_n=0.0,
                estimated_mass_kg=0.0,
                delta_tau_nm=(),
                jacobian_z_norm=0.0,
                method="unavailable",
                valid=False,
                reason="Failed to sample post-lift arm state",
            )
        q1, tau1 = sampled
        q0 = np.asarray(baseline.q_rad, dtype=np.float64)
        tau0 = np.asarray(baseline.tau_nm, dtype=np.float64)
        n = min(q1.size, tau1.size, q0.size, tau0.size)
        q1, tau1, tau0 = q1[:n], tau1[:n], tau0[:n]

        dtau = tau1 - tau0
        g1 = self._compute_gravity(q1, n, controller=controller)
        if baseline.gravity_nm is not None and g1 is not None and len(baseline.gravity_nm) >= n:
            g0 = np.asarray(baseline.gravity_nm[:n], dtype=np.float64)
            dtau = dtau - (g1 - g0)

        jz, method = self._compute_jacobian_z(q1, n, controller=controller)
        if jz is None:
            return ArmPayloadEstimate(
                estimated_weight_n=0.0,
                estimated_mass_kg=0.0,
                delta_tau_nm=tuple(float(v) for v in dtau),
                jacobian_z_norm=0.0,
                method="unavailable",
                valid=False,
                reason="Pinocchio Jacobian unavailable",
            )

        return estimate_weight_from_torque_delta(
            dtau,
            jz,
            min_jacobian_z_norm=self.config.min_jacobian_z_norm,
            min_weight_n=self.config.min_weight_n,
            max_weight_n=self.config.max_weight_n,
            method=method,
        )

    def apply_feedforward(
        self,
        grasp_driver: Any,
        estimate: ArmPayloadEstimate,
        *,
        friction_mu: float = 0.55,
    ) -> ArmPayloadEstimate:
        """Feed a valid payload estimate forward into `grasp_driver.apply_gravity_feedforward`."""
        if not (self.config.enabled and estimate.valid):
            return estimate
        fn = getattr(grasp_driver, "apply_gravity_feedforward", None)
        if fn is None:
            return estimate
        new_target = fn(
            estimate.estimated_weight_n,
            friction_mu=float(friction_mu),
            safety_factor=float(self.config.safety_factor),
            tighten_timeout_s=float(self.config.tighten_timeout_s),
        )
        return ArmPayloadEstimate(
            estimated_weight_n=estimate.estimated_weight_n,
            estimated_mass_kg=estimate.estimated_mass_kg,
            delta_tau_nm=estimate.delta_tau_nm,
            jacobian_z_norm=estimate.jacobian_z_norm,
            method=estimate.method,
            valid=estimate.valid,
            applied_target_force=float(new_target) if new_target is not None else None,
            reason=estimate.reason,
        )
