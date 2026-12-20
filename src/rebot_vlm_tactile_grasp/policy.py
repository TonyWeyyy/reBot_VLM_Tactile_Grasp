"""Safety-clamped translation from VLM physical assessment + tactile memory -> `rebot_tactile` configs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rebot_tactile import AutoGraspConfig, GraspConfig, GraspPreset, GraspPrior, TestLiftConfig

from .config import PolicyConfig
from .schemas import ForcePolicyPlan, GraspMemoryEntry, PhysicalGraspAssessment

_STIFFNESS_HINT_MAP = {
    "very_soft": 120.0,
    "soft": 360.0,
    "medium": 900.0,
    "rigid": 1650.0,
}

_FRICTION_MU_MAP = {
    "slippery": 0.35,
    "normal": 0.55,
    "grippy": 0.80,
}

_FRAGILITY_PEAK_HINT_MAP = {
    5: 350.0,
    4: 520.0,
    3: 870.0,
}


def _summarize_prior(prior: GraspPrior) -> Dict[str, Any]:
    return {
        "fragility": round(float(prior.fragility), 3) if prior.fragility is not None else None,
        "stiffness_hint": round(float(prior.stiffness_hint), 1) if prior.stiffness_hint is not None else None,
        "estimated_mass_kg": round(float(prior.estimated_mass_kg), 4) if prior.estimated_mass_kg is not None else None,
        "friction_mu_hint": round(float(prior.friction_mu_hint), 3),
        "approach_speed_scale": round(float(prior.approach_speed_scale), 2),
        "max_peak_taxel_hint": (
            round(float(prior.max_peak_taxel_hint), 1) if prior.max_peak_taxel_hint is not None else None
        ),
        "target_force_hint": (
            round(float(prior.target_force_hint), 1) if prior.target_force_hint is not None else None
        ),
    }


class ForcePolicyMapper:
    """Converts VLM physical properties & past tactile lessons into safe, calibrated tactile configs."""

    def __init__(self, policy_cfg: Optional[PolicyConfig] = None) -> None:
        self.cfg = policy_cfg or PolicyConfig()

    def build_grasp_prior(
        self,
        assessment: PhysicalGraspAssessment,
        *,
        memory_match: Optional[GraspMemoryEntry] = None,
        use_memory_bias: bool = True,
    ) -> GraspPrior:
        """Build a Scheme 3 `GraspPrior` fusing VLM physical cues with proven tactile memory."""
        fragility = max(0.0, min(1.0, (float(assessment.fragility_score) - 1.0) / 4.0))

        visual_k = _STIFFNESS_HINT_MAP.get(assessment.estimated_stiffness, 900.0)
        stiffness_hint: Optional[float] = visual_k
        if (
            use_memory_bias
            and memory_match is not None
            and memory_match.measured_stiffness_adc_per_mm is not None
            and memory_match.measured_stiffness_adc_per_mm > 0.0
        ):
            stiffness_hint = 0.35 * visual_k + 0.65 * float(memory_match.measured_stiffness_adc_per_mm)

        friction_mu_hint = _FRICTION_MU_MAP.get(assessment.surface_friction, 0.55)

        estimated_mass_kg: Optional[float]
        if (
            use_memory_bias
            and memory_match is not None
            and memory_match.measured_weight_n is not None
            and memory_match.measured_weight_n > 0.0
        ):
            estimated_mass_kg = float(memory_match.measured_weight_n) / 9.80665
        elif assessment.contents_uncertain and assessment.fragility_score >= 4:
            # Avoid over-pressing uncertain fragile cups before micro-lift differential weighing
            estimated_mass_kg = None
        else:
            estimated_mass_kg = max(0.001, float(assessment.estimated_weight_g) / 1000.0)

        if assessment.fragility_score >= 4:
            approach_speed_scale = 0.75
        elif assessment.fragility_score == 3:
            approach_speed_scale = 0.90
        else:
            approach_speed_scale = 1.0

        peak_hint = _FRAGILITY_PEAK_HINT_MAP.get(assessment.fragility_score)
        if peak_hint is not None:
            peak_hint = min(float(self.cfg.hard_max_peak_taxel), float(peak_hint))

        target_force_hint: Optional[float] = None
        if (
            use_memory_bias
            and memory_match is not None
            and memory_match.success
            and memory_match.final_force > 0.0
            and not memory_match.buckling_detected
        ):
            capped = min(float(self.cfg.hard_max_target_force), float(memory_match.final_force))
            if assessment.fragility_score >= 5:
                capped = min(capped, 610.0)
            elif assessment.fragility_score == 4:
                capped = min(capped, 970.0)
            target_force_hint = max(80.0, capped)

        return GraspPrior(
            fragility=fragility,
            stiffness_hint=stiffness_hint,
            estimated_mass_kg=estimated_mass_kg,
            friction_mu_hint=friction_mu_hint,
            approach_speed_scale=approach_speed_scale,
            max_peak_taxel_hint=peak_hint,
            target_force_hint=target_force_hint,
        )

    def build_plan(
        self,
        assessment: PhysicalGraspAssessment,
        *,
        memory_match: Optional[GraspMemoryEntry] = None,
        use_memory_bias: bool = True,
        stepless_auto: Optional[bool] = None,
    ) -> Tuple[ForcePolicyPlan, GraspConfig, TestLiftConfig]:
        """Synthesize a clamped `ForcePolicyPlan`, `GraspConfig`, and `TestLiftConfig`."""
        notes: List[str] = []
        prior = self.build_grasp_prior(
            assessment,
            memory_match=memory_match,
            use_memory_bias=use_memory_bias,
        )
        prior_summary = _summarize_prior(prior)
        use_auto = self.cfg.stepless_auto_mode if stepless_auto is None else bool(stepless_auto)

        if use_auto:
            gcfg = GraspConfig.from_preset(GraspPreset.AUTO)
            auto_cfg = gcfg.auto_config if gcfg.auto_config is not None else AutoGraspConfig()
            for k, v in (self.cfg.auto_grasp_overrides or {}).items():
                if hasattr(auto_cfg, k):
                    cur = getattr(auto_cfg, k)
                    if isinstance(cur, bool):
                        setattr(auto_cfg, k, bool(v))
                    elif isinstance(cur, int) and not isinstance(cur, bool):
                        setattr(auto_cfg, k, int(v))
                    elif isinstance(cur, float):
                        setattr(auto_cfg, k, float(v))
                    else:
                        setattr(auto_cfg, k, v)
            auto_cfg.max_hold_ceiling = min(
                float(auto_cfg.max_hold_ceiling),
                float(self.cfg.hard_max_target_force * 1.6),
            )
            auto_cfg.max_peak_taxel = min(
                float(auto_cfg.max_peak_taxel),
                float(self.cfg.hard_max_peak_taxel),
            )
            auto_cfg.max_torque_nm = min(
                float(auto_cfg.max_torque_nm),
                float(self.cfg.hard_max_torque_nm),
            )
            if prior.max_peak_taxel_hint is not None:
                auto_cfg.max_peak_taxel = min(auto_cfg.max_peak_taxel, float(prior.max_peak_taxel_hint))
                auto_cfg.probe_max_peak_taxel = min(
                    float(auto_cfg.probe_max_peak_taxel),
                    float(prior.max_peak_taxel_hint),
                )
            gcfg.auto_config = auto_cfg
            gcfg.max_hold_force = round(auto_cfg.max_hold_ceiling, 1)
            gcfg.max_peak_taxel = round(auto_cfg.max_peak_taxel, 1)
            gcfg.max_torque_nm = round(auto_cfg.max_torque_nm, 2)
            gcfg.preset_name = GraspPreset.AUTO.value
            if prior.target_force_hint is not None:
                gcfg.target_force = round(min(self.cfg.hard_max_target_force, prior.target_force_hint), 1)
                notes.append(f"Scheme 3 AUTO seeded with memory target_force_hint={gcfg.target_force:.0f}")
            notes.append("Scheme 3 stepless AUTO mode: probing + GraspPrior fusion + live PI slip servo")
            if self.cfg.gravity_feedforward_enabled:
                notes.append("Gravity feedforward enabled during micro-lift")

            tl_cfg = TestLiftConfig(
                enabled=bool(self.cfg.auto_enable_test_lift),
                lift_distance_m=self.cfg.default_test_lift_distance_m,
                lift_duration_s=self.cfg.default_test_lift_duration_s,
                hold_observe_s=self.cfg.default_test_lift_observe_s,
                max_escalations=self.cfg.default_max_escalations,
                escalate_by_preset=False,
                live_servo_during_lift=True,
            )
            plan = ForcePolicyPlan(
                preset_name=GraspPreset.AUTO.value,
                grasp_strategy=assessment.grasp_strategy,
                target_force=gcfg.target_force,
                max_peak_taxel=gcfg.max_peak_taxel,
                max_hold_force=gcfg.max_hold_force,
                max_torque_nm=gcfg.max_torque_nm,
                kp_scale=gcfg.kp_scale,
                fine_step_mm=gcfg.fine_step_mm,
                enable_test_lift=tl_cfg.enabled,
                test_lift_distance_m=tl_cfg.lift_distance_m,
                test_lift_duration_s=tl_cfg.lift_duration_s,
                test_lift_observe_s=tl_cfg.hold_observe_s,
                test_lift_max_escalations=tl_cfg.max_escalations,
                memory_applied=bool(
                    use_memory_bias
                    and memory_match is not None
                    and (
                        memory_match.measured_weight_n is not None
                        or memory_match.measured_stiffness_adc_per_mm is not None
                        or prior.target_force_hint is not None
                    )
                ),
                notes=notes,
                stepless_auto=True,
                grasp_prior_summary=prior_summary,
                gravity_feedforward_enabled=bool(self.cfg.gravity_feedforward_enabled),
            )
            return plan, gcfg, tl_cfg

        preset = GraspPreset(assessment.recommended_preset)

        # 1. Hard fragility safety guard (prevent VLM from picking heavy/firm on crushable items)
        if assessment.fragility_score >= 5 and preset.level > GraspPreset.FRAGILE.level:
            notes.append(f"Fragility=5 clamped preset {preset.value} -> ultra_fragile")
            preset = GraspPreset.ULTRA_FRAGILE
        elif assessment.fragility_score == 4 and preset.level > GraspPreset.SOFT.level:
            notes.append(f"Fragility=4 clamped preset {preset.value} -> fragile")
            preset = GraspPreset.FRAGILE

        # 2. Experience memory bias (bounded to prevent runaway "force ratchet"):
        #    - Promote at most +1 preset tier above VLM's visual assessment.
        #    - Never let memory promote soft/very_soft/fragile>=3 objects above `standard` (L4),
        #      preventing plush toys or paper cups from ratcheting up to `heavy`/`firm`.
        memory_applied = False
        if use_memory_bias and memory_match is not None and memory_match.success:
            try:
                mem_preset = GraspPreset(memory_match.final_preset)
                # Compute safe ceiling for memory-driven promotion
                is_soft_or_fragile = (
                    assessment.fragility_score >= 3
                    or assessment.estimated_stiffness in ("very_soft", "soft")
                )
                if assessment.fragility_score >= 5:
                    max_mem_level = GraspPreset.SOFT.level
                elif assessment.fragility_score == 4:
                    max_mem_level = GraspPreset.SOFT.level
                elif is_soft_or_fragile:
                    max_mem_level = GraspPreset.STANDARD.level
                else:
                    max_mem_level = GraspPreset.FIRM.level

                # Step up at most +1 tier from VLM's visual baseline
                capped_level = min(mem_preset.level, preset.level + 1, max_mem_level)
                if (
                    memory_match.slipped
                    and capped_level > preset.level
                    and memory_match.overshoot_releases < 6
                ):
                    target_preset = next(p for p in GraspPreset if p.level == capped_level)
                    notes.append(
                        f"Memory override (bounded +1): past grasp slipped -> promoting "
                        f"{preset.value} -> {target_preset.value} (memory had {mem_preset.value})"
                    )
                    preset = target_preset
                    memory_applied = True
                elif memory_match.overshoot_releases > 0 and mem_preset.level < preset.level:
                    notes.append(
                        f"Memory override: past grasp overshot -> softening {preset.value} -> {mem_preset.value}"
                    )
                    preset = mem_preset
                    memory_applied = True
            except ValueError:
                pass

        # 3. Start from calibrated 6-level rebot_tactile baseline
        gcfg = GraspConfig.from_preset(preset)

        # 4. Continuous force adjustment from VLM multiplier + surface friction + memory blend
        mult = max(
            self.cfg.min_force_multiplier,
            min(self.cfg.max_force_multiplier, float(assessment.force_multiplier)),
        )
        if assessment.surface_friction == "slippery" and assessment.fragility_score <= 3:
            mult = min(self.cfg.max_force_multiplier, mult * 1.12)
            notes.append("Slippery surface -> +12% target_force margin")
        elif assessment.surface_friction == "grippy" and assessment.fragility_score >= 4:
            mult = max(self.cfg.min_force_multiplier, mult * 0.92)

        target_force = gcfg.target_force * mult

        if use_memory_bias and memory_match is not None and memory_match.success and memory_match.final_force > 0:
            # Gentle 50/50 blend toward proven real steady holding force (within preset envelope)
            blended = 0.5 * target_force + 0.5 * memory_match.final_force
            lo = gcfg.target_force * 0.70
            hi = min(gcfg.max_hold_force * 0.85, gcfg.target_force * 1.35)
            target_force = max(lo, min(hi, blended))
            memory_applied = True
            notes.append(f"Blended target_force with past real hold ({memory_match.final_force:.0f})")

        # 5. Enforce hard hardware ceilings
        gcfg.target_force = round(min(self.cfg.hard_max_target_force, max(80.0, target_force)), 1)
        gcfg.max_peak_taxel = round(min(self.cfg.hard_max_peak_taxel, gcfg.max_peak_taxel), 1)
        gcfg.max_hold_force = round(
            min(self.cfg.hard_max_target_force * 1.6, max(gcfg.max_hold_force, gcfg.target_force * 1.8)),
            1,
        )
        gcfg.max_torque_nm = round(min(self.cfg.hard_max_torque_nm, gcfg.max_torque_nm), 2)
        gcfg.preset_name = preset.value

        # 6. Auto-enable cautious 2 cm micro test-lift whenever weight/contents are uncertain,
        #    object is soft/slippery, or past memory recorded slip.
        enable_tl = bool(
            self.cfg.auto_enable_test_lift
            and (
                assessment.contents_uncertain
                or assessment.surface_friction == "slippery"
                or assessment.estimated_weight_g >= 180.0
                or preset.level <= GraspPreset.SOFT.level
                or (memory_match is not None and memory_match.slipped)
            )
        )
        # On fragile items, limit auto-escalation steps to protect against crushing
        max_esc = (
            min(2, self.cfg.default_max_escalations)
            if assessment.fragility_score >= 4
            else self.cfg.default_max_escalations
        )
        tl_cfg = TestLiftConfig(
            enabled=enable_tl,
            lift_distance_m=self.cfg.default_test_lift_distance_m,
            lift_duration_s=self.cfg.default_test_lift_duration_s,
            hold_observe_s=self.cfg.default_test_lift_observe_s,
            max_escalations=max_esc,
            escalate_by_preset=True,
        )

        plan = ForcePolicyPlan(
            preset_name=preset.value,
            grasp_strategy=assessment.grasp_strategy,
            target_force=gcfg.target_force,
            max_peak_taxel=gcfg.max_peak_taxel,
            max_hold_force=gcfg.max_hold_force,
            max_torque_nm=gcfg.max_torque_nm,
            kp_scale=gcfg.kp_scale,
            fine_step_mm=gcfg.fine_step_mm,
            enable_test_lift=tl_cfg.enabled,
            test_lift_distance_m=tl_cfg.lift_distance_m,
            test_lift_duration_s=tl_cfg.lift_duration_s,
            test_lift_observe_s=tl_cfg.hold_observe_s,
            test_lift_max_escalations=tl_cfg.max_escalations,
            memory_applied=memory_applied,
            notes=notes,
            stepless_auto=False,
            grasp_prior_summary=prior_summary,
            gravity_feedforward_enabled=bool(self.cfg.gravity_feedforward_enabled),
        )
        return plan, gcfg, tl_cfg
