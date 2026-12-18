"""Tests for safety-clamped ForcePolicyMapper and persistent GraspMemoryStore."""

from __future__ import annotations

from pathlib import Path

from rebot_vlm_tactile_grasp import (
    ForcePolicyMapper,
    GraspMemoryEntry,
    GraspMemoryStore,
    PhysicalGraspAssessment,
    PolicyConfig,
)


def test_policy_mapper_clamps_fragile_hallucination_and_enables_test_lift():
    mapper = ForcePolicyMapper(PolicyConfig())
    # Even if VLM mistakenly says 'firm' with multiplier 3.0 on a fragility=5 strawberry,
    # hard safety guard MUST clamp to ultra_fragile and keep force gentle!
    assessment = PhysicalGraspAssessment(
        target_name="ripe strawberry",
        material="soft fruit",
        fragility_score=5,
        estimated_stiffness="very_soft",
        surface_friction="normal",
        estimated_weight_g=20.0,
        contents_uncertain=False,
        recommended_preset="firm",
        force_multiplier=3.0,
        grasp_strategy="top_down",
    )
    plan, gcfg, tl_cfg = mapper.build_plan(assessment)
    assert plan.preset_name == "ultra_fragile"
    assert gcfg.target_force <= 450.0
    assert gcfg.max_peak_taxel <= 360.0
    assert gcfg.kp_scale <= 0.65
    assert tl_cfg.enabled is True
    assert tl_cfg.max_escalations <= 2


def test_policy_mapper_promotes_preset_using_past_slip_memory():
    mapper = ForcePolicyMapper(PolicyConfig())
    assessment = PhysicalGraspAssessment(
        target_name="opaque paper cup",
        material="thin paper",
        fragility_score=4,
        estimated_stiffness="soft",
        surface_friction="normal",
        estimated_weight_g=35.0,
        contents_uncertain=True,
        recommended_preset="fragile",
        force_multiplier=1.0,
        grasp_strategy="upright_side_grasp",
    )
    past = GraspMemoryEntry(
        timestamp="2026-12-04 17:00:00",
        object_key="opaque paper cup",
        target_name="opaque paper cup",
        material="thin paper",
        initial_preset="fragile",
        final_preset="soft",
        grasp_strategy="upright_side_grasp",
        success=True,
        final_force=790.0,
        peak_taxel=185.0,
        measured_stiffness_adc_per_mm=420.0,
        measured_stiffness_class="soft",
        slipped=True,
        escalations=1,
    )
    plan, gcfg, _ = mapper.build_plan(assessment, memory_match=past, use_memory_bias=True)
    assert plan.memory_applied is True
    assert plan.preset_name == "soft"
    assert gcfg.target_force > 600.0


def test_memory_store_persists_and_retrieves_fuzzy_matches(tmp_path: Path):
    mem_path = tmp_path / "memory.json"
    store = GraspMemoryStore(mem_path, enabled=True)
    store.record(
        GraspMemoryEntry(
            timestamp="2026-12-04 17:00:00",
            object_key="",
            target_name="light blue paper cup",
            material="thin paper",
            initial_preset="fragile",
            final_preset="soft",
            grasp_strategy="upright_side_grasp",
            success=True,
            final_force=760.0,
            peak_taxel=170.0,
            slipped=True,
            escalations=1,
        )
    )
    assert mem_path.is_file()

    # Reload from disk
    reloaded = GraspMemoryStore(mem_path, enabled=True)
    assert len(reloaded) == 1
    match = reloaded.find_best_match("paper cup", material="thin paper")
    assert match is not None
    assert match.final_preset == "soft"

    rel = reloaded.query_relevant("抓起纸杯", ["light blue paper cup", "red block"])
    assert len(rel) == 1
    assert rel[0].target_name == "light blue paper cup"


def test_policy_mapper_prevents_memory_force_ratchet_on_soft_toy():
    """Soft plush toys must never ratchet up to `heavy`/`firm` even if old memory recorded `firm`."""
    mapper = ForcePolicyMapper(PolicyConfig())
    assessment = PhysicalGraspAssessment(
        target_name="toy",
        material="soft fabric",
        fragility_score=3,
        estimated_stiffness="soft",
        surface_friction="normal",
        estimated_weight_g=45.0,
        contents_uncertain=False,
        recommended_preset="soft",
        force_multiplier=1.0,
        grasp_strategy="top_down",
    )
    runaway_mem = GraspMemoryEntry(
        timestamp="2026-12-04 22:20:21",
        object_key="toy",
        target_name="toy",
        material="soft fabric",
        initial_preset="heavy",
        final_preset="firm",
        grasp_strategy="top_down",
        success=True,
        final_force=3250.0,
        peak_taxel=1450.0,
        measured_stiffness_adc_per_mm=105.0,
        measured_stiffness_class="very_soft",
        slipped=True,
        escalations=2,
        overshoot_releases=2,
    )
    plan, gcfg, tl_cfg = mapper.build_plan(assessment, memory_match=runaway_mem, use_memory_bias=True)
    # Must cap at most +1 tier (soft -> standard), never heavy or firm!
    assert plan.preset_name == "standard"
    assert gcfg.target_force <= 5200.0
    assert gcfg.max_peak_taxel <= 1460.0
    assert tl_cfg.enabled is True


def test_policy_mapper_preserves_v13_firm_calibration_ceiling():
    mapper = ForcePolicyMapper(PolicyConfig())
    assessment = PhysicalGraspAssessment(
        target_name="metal water bottle",
        material="brushed stainless steel",
        fragility_score=1,
        estimated_stiffness="rigid",
        surface_friction="slippery",
        estimated_weight_g=450.0,
        contents_uncertain=False,
        recommended_preset="firm",
        force_multiplier=1.0,
        grasp_strategy="top_down",
    )
    plan, gcfg, _ = mapper.build_plan(assessment)
    assert plan.preset_name == "firm"
    assert gcfg.target_force >= 10160.0
    assert gcfg.max_peak_taxel >= 1760.0
    assert gcfg.max_hold_force >= 19310.0
