"""Safety-clamped translation from VLM physical assessment + tactile memory -> `rebot_tactile` configs."""

from __future__ import annotations

from typing import List, Optional, Tuple

from rebot_tactile import GraspConfig, GraspPreset, TestLiftConfig

from .config import PolicyConfig
from .schemas import ForcePolicyPlan, GraspMemoryEntry, PhysicalGraspAssessment


class ForcePolicyMapper:
    """Converts VLM physical properties & past tactile lessons into safe, calibrated tactile configs."""

    def __init__(self, policy_cfg: Optional[PolicyConfig] = None) -> None:
        self.cfg = policy_cfg or PolicyConfig()

    def build_plan(
        self,
        assessment: PhysicalGraspAssessment,
        *,
        memory_match: Optional[GraspMemoryEntry] = None,
        use_memory_bias: bool = True,
    ) -> Tuple[ForcePolicyPlan, GraspConfig, TestLiftConfig]:
        """Synthesize a clamped `ForcePolicyPlan`, `GraspConfig`, and `TestLiftConfig`."""
        notes: List[str] = []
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
        )
        return plan, gcfg, tl_cfg
