"""End-to-end closed-loop VLM -> 6-level tactile policy -> execution -> experience memory pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from rebot_tactile import GraspConfig, GraspPrior, GraspResult, TestLiftConfig, TestLiftResult

from .backends import ImageInput, VLMBackend, create_vlm_backend
from .config import PolicyConfig, VLMGraspConfig
from .gravity_feedforward import GravityFeedforwardConfig
from .memory import GraspMemoryStore, normalize_object_key
from .policy import ForcePolicyMapper
from .schemas import (
    CandidateObject,
    ChatMessage,
    ConversationalActionPlan,
    ForcePolicyPlan,
    GraspMemoryEntry,
    PhysicalGraspAssessment,
)


_EXPLICIT_FORCE_KEYWORDS = (
    "再轻",
    "更轻",
    "轻一点",
    "轻些",
    "小一点力",
    "再重",
    "更重",
    "重一点",
    "再紧",
    "更紧",
    "紧一点",
    "大一点力",
    "lighter",
    "gentler",
    "softer",
    "stronger",
    "firmer",
    "ultra_fragile",
    "fragile",
    "standard",
    "heavy",
    "firm",
)

_CN_EN_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("纸杯", "咖啡杯", "水杯", "杯子", "杯", "马克杯"), ("cup", "mug", "coffee cup", "paper cup")),
    (("玩具", "玩偶", "公仔", "娃娃", "毛绒"), ("toy", "plush", "doll")),
    (("积木", "方块", "乐高", "红块"), ("block", "cube", "square", "lego")),
    (("盘子", "银盘", "铁盘", "托盘", "盘"), ("plate", "tray", "silver plate", "metal container")),
    (("盒子", "箱子", "容器", "盒", "箱"), ("box", "container")),
    (("碗",), ("bowl",)),
    (("水瓶", "瓶子", "矿泉水", "瓶"), ("bottle", "water_bottle")),
    (("香蕉",), ("banana",)),
    (("工具",), ("tool",)),
)


_STEPLESS_AUTO_KEYWORDS = (
    "无极",
    "无级",
    "自动感知",
    "stepless",
    "auto mode",
    "preset auto",
    "preset:auto",
)

_DISCRETE_PRESET_KEYWORDS = (
    "ultra_fragile",
    "fragile",
    "soft",
    "standard",
    "heavy",
    "firm",
)


def _has_explicit_force_override(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in _EXPLICIT_FORCE_KEYWORDS)


def _requests_stepless_auto(text: str) -> bool:
    low = (text or "").lower()
    if any(kw in low for kw in _DISCRETE_PRESET_KEYWORDS):
        return False
    return any(kw in low for kw in _STEPLESS_AUTO_KEYWORDS)


def _match_candidate_by_name(
    name: Optional[str],
    candidates: Sequence[CandidateObject],
    *,
    exclude_id: Optional[int] = None,
) -> Optional[CandidateObject]:
    if not name or not candidates:
        return None
    n_low = str(name).strip().lower()
    # 1) Direct substring match
    for c in candidates:
        if exclude_id is not None and c.candidate_id == exclude_id:
            continue
        lbl = c.label.lower()
        if lbl in n_low or n_low in lbl:
            return c
    # 2) Chinese <-> English semantic alias match
    for cn_keys, en_keys in _CN_EN_ALIASES:
        if any(k in n_low for k in cn_keys) or any(k in n_low for k in en_keys):
            for c in candidates:
                if exclude_id is not None and c.candidate_id == exclude_id:
                    continue
                lbl = c.label.lower()
                if any(ek in lbl for ek in en_keys) or any(ck in lbl for ck in cn_keys):
                    return c
    return None


@dataclass
class VLMGraspPlanResult:
    """Complete pre-grasp reasoning & safety-clamped tactile configuration package."""

    instruction: str
    assessment: PhysicalGraspAssessment
    policy_plan: ForcePolicyPlan
    grasp_config: GraspConfig
    test_lift_config: TestLiftConfig
    selected_candidate: Optional[CandidateObject] = None
    memory_match: Optional[GraspMemoryEntry] = None
    grasp_prior: Optional[GraspPrior] = None


@dataclass
class ChatTurnPlanResult:
    """Result of one multi-turn VLM conversational turn (reply + optional grasp/place plan)."""

    user_message: str
    action_plan: ConversationalActionPlan
    grasp_plan: Optional[VLMGraspPlanResult] = None
    place_candidate: Optional[CandidateObject] = None


class VLMTactileGraspPipeline:
    """Orchestrates VLM physical inference, safety-clamped force synthesis, tactile execution & learning."""

    def __init__(
        self,
        config: VLMGraspConfig,
        *,
        backend: Optional[VLMBackend] = None,
        backend_name: Optional[str] = None,
        memory: Optional[GraspMemoryStore] = None,
    ) -> None:
        self.config = config
        self.backend = backend if backend is not None else create_vlm_backend(config, backend_name=backend_name)
        self.mapper = ForcePolicyMapper(config.policy)
        mem_path = config.resolve_path(config.memory.path)
        self.memory = memory if memory is not None else GraspMemoryStore(mem_path, enabled=config.memory.enabled)

    def switch_backend(self, backend_name: str) -> VLMBackend:
        """Hot-switch VLM backend at runtime (`local` / `dashscope` / `gemini` / `mock`)."""
        self.config.active_backend = str(backend_name).strip().lower()
        self.backend = create_vlm_backend(self.config, backend_name=self.config.active_backend)
        return self.backend

    def plan_grasp(
        self,
        image: ImageInput,
        instruction: str,
        *,
        candidates: Optional[Sequence[CandidateObject]] = None,
        is_bgr: bool = True,
        stepless_auto: Optional[bool] = None,
    ) -> VLMGraspPlanResult:
        """Analyze scene + instruction with VLM & memory, returning actionable tactile configs."""
        cand_list = list(candidates or [])
        mem_context = (
            self.memory.query_relevant(
                instruction,
                [c.label for c in cand_list],
                limit=self.config.memory.max_prompt_examples,
            )
            if self.memory.enabled
            else []
        )

        assessment = self.backend.analyze_scene(
            image,
            instruction,
            candidates=cand_list or None,
            memory_entries=mem_context or None,
            is_bgr=is_bgr,
        )

        selected_cand: Optional[CandidateObject] = None
        if cand_list:
            if assessment.selected_candidate_id is not None:
                for c in cand_list:
                    if c.candidate_id == assessment.selected_candidate_id:
                        selected_cand = c
                        break
            if selected_cand is None:
                selected_cand = _match_candidate_by_name(assessment.target_name, cand_list)
            if selected_cand is None:
                selected_cand = max(cand_list, key=lambda c: c.confidence)
                assessment.selected_candidate_id = selected_cand.candidate_id

        mem_match = (
            self.memory.find_best_match(assessment.target_name, material=assessment.material)
            if self.memory.enabled
            else None
        )
        use_mem = bool(self.config.memory.use_memory_bias and not _has_explicit_force_override(instruction))
        eff_auto = stepless_auto if stepless_auto is not None else (True if _requests_stepless_auto(instruction) else None)
        grasp_prior = self.mapper.build_grasp_prior(
            assessment,
            memory_match=mem_match,
            use_memory_bias=use_mem,
        )
        policy_plan, grasp_cfg, test_lift_cfg = self.mapper.build_plan(
            assessment,
            memory_match=mem_match,
            use_memory_bias=use_mem,
            stepless_auto=eff_auto,
        )

        return VLMGraspPlanResult(
            instruction=instruction,
            assessment=assessment,
            policy_plan=policy_plan,
            grasp_config=grasp_cfg,
            test_lift_config=test_lift_cfg,
            selected_candidate=selected_cand,
            memory_match=mem_match,
            grasp_prior=grasp_prior,
        )

    def plan_chat_turn(
        self,
        image: ImageInput,
        user_message: str,
        *,
        history: Optional[Sequence[ChatMessage]] = None,
        candidates: Optional[Sequence[CandidateObject]] = None,
        robot_status: Optional[dict] = None,
        is_bgr: bool = True,
        stepless_auto: Optional[bool] = None,
    ) -> ChatTurnPlanResult:
        """Run one multi-turn conversational VLM turn and synthesize safety-clamped grasp/place plans."""
        cand_list = list(candidates or [])
        mem_context = (
            self.memory.query_relevant(
                user_message,
                [c.label for c in cand_list],
                limit=self.config.memory.max_prompt_examples,
            )
            if self.memory.enabled
            else []
        )

        action_plan = self.backend.chat_plan(
            image,
            user_message,
            history=history,
            candidates=cand_list or None,
            memory_entries=mem_context or None,
            robot_status=robot_status,
            is_bgr=is_bgr,
        )

        grasp_plan: Optional[VLMGraspPlanResult] = None
        selected_cand: Optional[CandidateObject] = None
        if action_plan.action in ("grasp", "pick_and_place") and action_plan.assessment is not None:
            assessment = action_plan.assessment
            if cand_list:
                if assessment.selected_candidate_id is not None:
                    for c in cand_list:
                        if c.candidate_id == assessment.selected_candidate_id:
                            selected_cand = c
                            break
                if selected_cand is None:
                    selected_cand = _match_candidate_by_name(assessment.target_name, cand_list)
                if selected_cand is None:
                    selected_cand = max(cand_list, key=lambda c: c.confidence)
                    assessment.selected_candidate_id = selected_cand.candidate_id

            mem_match = (
                self.memory.find_best_match(assessment.target_name, material=assessment.material)
                if self.memory.enabled
                else None
            )
            use_mem = bool(self.config.memory.use_memory_bias and not _has_explicit_force_override(user_message))
            eff_auto = stepless_auto if stepless_auto is not None else (True if _requests_stepless_auto(user_message) else None)
            grasp_prior = self.mapper.build_grasp_prior(
                assessment,
                memory_match=mem_match,
                use_memory_bias=use_mem,
            )
            policy_plan, grasp_cfg, test_lift_cfg = self.mapper.build_plan(
                assessment,
                memory_match=mem_match,
                use_memory_bias=use_mem,
                stepless_auto=eff_auto,
            )
            grasp_plan = VLMGraspPlanResult(
                instruction=user_message,
                assessment=assessment,
                policy_plan=policy_plan,
                grasp_config=grasp_cfg,
                test_lift_config=test_lift_cfg,
                selected_candidate=selected_cand,
                memory_match=mem_match,
                grasp_prior=grasp_prior,
            )

        place_cand: Optional[CandidateObject] = None
        if action_plan.action in ("pick_and_place", "place") and cand_list:
            if action_plan.place_candidate_id is not None:
                for c in cand_list:
                    if c.candidate_id == action_plan.place_candidate_id:
                        place_cand = c
                        break
            if place_cand is None and action_plan.place_target_name:
                place_cand = _match_candidate_by_name(
                    action_plan.place_target_name,
                    cand_list,
                    exclude_id=selected_cand.candidate_id if selected_cand is not None else None,
                )
            if place_cand is None:
                # Also try matching destination directly from operator's raw Chinese/English message
                place_cand = _match_candidate_by_name(
                    user_message,
                    cand_list,
                    exclude_id=selected_cand.candidate_id if selected_cand is not None else None,
                )

        return ChatTurnPlanResult(
            user_message=user_message,
            action_plan=action_plan,
            grasp_plan=grasp_plan,
            place_candidate=place_cand,
        )

    @staticmethod
    def apply_to_grasp_driver(
        grasp_driver: Any,
        plan_result: VLMGraspPlanResult,
        *,
        policy_cfg: Optional[PolicyConfig] = None,
    ) -> None:
        """Apply synthesized `GraspConfig`, `kp_scale`, `TestLiftConfig`, `GraspPrior`, and gravity-FF settings."""
        gcfg = plan_result.grasp_config
        prev_cfg = getattr(grasp_driver, "grasp_config", None)
        if prev_cfg is not None and getattr(prev_cfg, "slip_config", None) is not None:
            gcfg.slip_config = prev_cfg.slip_config

        if hasattr(grasp_driver, "grasp_config"):
            grasp_driver.grasp_config = gcfg
        if hasattr(grasp_driver, "test_lift_config"):
            grasp_driver.test_lift_config = plan_result.test_lift_config

        adapter = getattr(grasp_driver, "_adapter", None)
        if adapter is not None and hasattr(adapter, "set_kp_scale"):
            adapter.set_kp_scale(gcfg.kp_scale)

        ctrl = getattr(grasp_driver, "_controller", None)
        if ctrl is not None:
            ctrl.config = gcfg

        # Attach Scheme 3 forward-compatible prior & gravity-feedforward metadata
        setattr(grasp_driver, "_pending_grasp_prior", plan_result.grasp_prior)
        setattr(
            grasp_driver,
            "_pending_friction_mu",
            float(plan_result.grasp_prior.friction_mu_hint) if plan_result.grasp_prior is not None else 0.55,
        )
        if policy_cfg is not None:
            ff_cfg = GravityFeedforwardConfig(
                enabled=bool(policy_cfg.gravity_feedforward_enabled and plan_result.policy_plan.gravity_feedforward_enabled),
                safety_factor=float(policy_cfg.gravity_feedforward_safety_factor),
                min_weight_n=float(policy_cfg.gravity_feedforward_min_weight_n),
                max_weight_n=float(policy_cfg.gravity_feedforward_max_weight_n),
                sample_count=int(policy_cfg.gravity_feedforward_samples),
            )
        else:
            ff_cfg = GravityFeedforwardConfig(enabled=bool(plan_result.policy_plan.gravity_feedforward_enabled))
        setattr(grasp_driver, "_gravity_ff_config", ff_cfg)

    def record_execution_outcome(
        self,
        plan_result: VLMGraspPlanResult,
        grasp_result: Optional[GraspResult],
        test_lift_result: Optional[TestLiftResult] = None,
        *,
        sequence_success: Optional[bool] = None,
        transport_slip_recoveries: int = 0,
        transport_slip_escalations: int = 0,
        final_preset_override: Optional[str] = None,
        final_force_override: Optional[float] = None,
        final_peak_taxel_override: Optional[float] = None,
        final_force_n_override: Optional[float] = None,
        measured_weight_n: Optional[float] = None,
    ) -> Optional[GraspMemoryEntry]:
        """Persist real tactile stiffness, slip, and final force feedback into `GraspMemoryStore`."""
        if grasp_result is None:
            return None

        final_preset = (
            final_preset_override
            or (test_lift_result.final_preset if test_lift_result and test_lift_result.final_preset else None)
            or grasp_result.preset_name
            or plan_result.policy_plan.preset_name
        )
        if final_force_override is not None and final_force_override > 0.0:
            final_force = float(final_force_override)
        elif test_lift_result is not None and test_lift_result.final_force > 0.0:
            final_force = float(test_lift_result.final_force)
        else:
            final_force = float(grasp_result.final_force)
        peak_taxel = max(
            float(grasp_result.peak_taxel),
            float(test_lift_result.peak_taxel) if test_lift_result is not None else 0.0,
            float(final_peak_taxel_override) if final_peak_taxel_override is not None else 0.0,
        )
        overall_ok = (
            bool(grasp_result.success)
            and (True if test_lift_result is None else bool(test_lift_result.success))
            and (True if sequence_success is None else bool(sequence_success))
        )
        slipped = bool(
            (test_lift_result.slipped if test_lift_result is not None else False)
            or (grasp_result.slip_recoveries > 0)
            or (transport_slip_recoveries > 0)
            or (transport_slip_escalations > 0)
            or (sequence_success is False and grasp_result.success)
        )
        escalations = (
            (int(test_lift_result.escalations) if test_lift_result is not None else 0)
            + max(0, int(transport_slip_escalations))
        )

        if final_force_n_override is not None and final_force_n_override > 0.0:
            final_force_n = float(final_force_n_override)
        elif test_lift_result is not None and test_lift_result.final_force_n is not None:
            final_force_n = test_lift_result.final_force_n
        else:
            final_force_n = grasp_result.final_force_n

        probe_res = getattr(grasp_result, "probe_result", None)
        stiff_val = grasp_result.estimated_stiffness_adc_per_mm
        if stiff_val is None and probe_res is not None:
            stiff_val = getattr(probe_res, "apparent_stiffness_adc_per_mm", None)
        buckled = bool(getattr(probe_res, "buckling_detected", False)) if probe_res is not None else False
        firmness = getattr(probe_res, "firmness_score", None) if probe_res is not None else None
        weight_n_val = float(measured_weight_n) if (measured_weight_n is not None and measured_weight_n > 0.0) else None

        entry = GraspMemoryEntry(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            object_key=normalize_object_key(plan_result.assessment.target_name),
            target_name=plan_result.assessment.target_name,
            material=plan_result.assessment.material,
            initial_preset=plan_result.policy_plan.preset_name,
            final_preset=final_preset,
            grasp_strategy=plan_result.policy_plan.grasp_strategy,
            success=overall_ok,
            final_force=float(final_force),
            peak_taxel=float(peak_taxel),
            measured_stiffness_adc_per_mm=stiff_val,
            measured_stiffness_class=grasp_result.stiffness_class,
            slipped=slipped,
            escalations=escalations,
            overshoot_releases=int(grasp_result.overshoot_releases),
            final_force_n=final_force_n,
            measured_weight_n=weight_n_val,
            buckling_detected=buckled,
            firmness_score=float(firmness) if firmness is not None else None,
        )
        if self.memory.enabled:
            self.memory.record(entry)
        return entry
