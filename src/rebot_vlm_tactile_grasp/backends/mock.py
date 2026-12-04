"""Deterministic offline physics-heuristic mock VLM backend for tests & dry-run demos."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple

from ..schemas import (
    CandidateObject,
    ChatMessage,
    ConversationalActionPlan,
    GraspMemoryEntry,
    PhysicalGraspAssessment,
)
from .base import ImageInput, VLMBackend


class MockVLMBackend(VLMBackend):
    """Offline heuristic backend that mimics VLM physical reasoning without GPU/network."""

    def analyze_scene(
        self,
        image: ImageInput,
        instruction: str,
        *,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        is_bgr: bool = True,
    ) -> PhysicalGraspAssessment:
        del image, is_bgr
        t0 = time.monotonic()
        instr_l = (instruction or "").lower()

        chosen: Optional[CandidateObject] = None
        if candidates:
            # Score candidate overlap with instruction tokens
            best_score = -1
            for c in candidates:
                label_l = c.label.lower()
                tokens = [tok for tok in label_l.replace("_", " ").split() if len(tok) >= 2]
                score = sum(2 for tok in tokens if tok in instr_l)
                if label_l in instr_l:
                    score += 5
                # Handle Chinese common object hints
                cn_map = {
                    "纸杯": ("cup", "paper cup", "coffee cup"),
                    "杯": ("cup", "mug"),
                    "水瓶": ("bottle", "water bottle"),
                    "瓶": ("bottle",),
                    "草莓": ("strawberry",),
                    "豆腐": ("tofu",),
                    "香蕉": ("banana",),
                    "积木": ("block", "cube", "lego"),
                    "工具": ("tool",),
                }
                for cn_kw, en_kws in cn_map.items():
                    if cn_kw in instr_l and any(ek in label_l for ek in en_kws):
                        score += 6
                if score > best_score:
                    best_score = score
                    chosen = c
            if chosen is None:
                chosen = candidates[0]

        name = chosen.label if chosen is not None else (instruction.strip() or "object")
        text = f"{name} {instr_l}".lower()

        if any(k in text for k in ("strawberry", "草莓", "tofu", "豆腐", "tomato", "grape", "berry")):
            preset, frag, stiff, fric, weight, uncertain, strat, mat = (
                "ultra_fragile", 5, "very_soft", "normal", 25.0, False, "top_down", "soft fruit/tofu"
            )
        elif any(k in text for k in ("paper cup", "纸杯", "coffee cup", "cup", "鸡蛋", "egg")):
            is_cup = any(k in text for k in ("cup", "杯"))
            preset, frag, stiff, fric, weight, uncertain, strat, mat = (
                "fragile", 4, "soft", "normal", 35.0, is_cup,
                "upright_side_grasp" if is_cup else "top_down",
                "thin paper" if is_cup else "eggshell",
            )
        elif any(k in text for k in ("banana", "香蕉", "sponge", "海绵", "bread", "面包", "plush")):
            preset, frag, stiff, fric, weight, uncertain, strat, mat = (
                "soft", 3, "soft", "normal", 120.0, False, "top_down", "soft organic/foam"
            )
        elif any(k in text for k in ("mug", "马克杯", "ceramic", "陶瓷")):
            preset, frag, stiff, fric, weight, uncertain, strat, mat = (
                "heavy", 3, "rigid", "slippery", 340.0, True, "upright_side_grasp", "ceramic"
            )
        elif any(k in text for k in ("water bottle", "水瓶", "bottle", "metal", "tool", "金属", "工具")):
            is_full = any(k in text for k in ("full", "满", "heavy", "重", "metal", "tool", "金属", "工具"))
            preset = "firm" if is_full else "heavy"
            frag, stiff, fric, weight, uncertain, strat, mat = (
                2, "rigid", "slippery", 520.0 if is_full else 300.0, True, "top_down", "smooth PET/metal"
            )
        else:
            preset, frag, stiff, fric, weight, uncertain, strat, mat = (
                "standard", 2, "medium", "normal", 160.0, False, "top_down", "rigid plastic/wood"
            )

        # Honor explicit past tactile memory if matching object exists
        mem_note = ""
        if memory_entries:
            for m in memory_entries:
                if m.success and (m.target_name.lower() in text or text in m.target_name.lower()):
                    preset = m.final_preset
                    mem_note = f" Adjusted using past memory ({m.final_preset}, F={m.final_force:.0f})."
                    break

        return PhysicalGraspAssessment(
            target_name=name,
            material=mat,
            selected_candidate_id=chosen.candidate_id if chosen is not None else None,
            fragility_score=frag,
            estimated_stiffness=stiff,
            surface_friction=fric,
            estimated_weight_g=weight,
            contents_uncertain=uncertain,
            recommended_preset=preset,
            force_multiplier=1.0,
            grasp_strategy=strat,
            reasoning=f"Offline heuristic matched '{name}' ({mat}, fragility={frag}/5).{mem_note}",
            confidence=0.85,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=time.monotonic() - t0,
        )

    @staticmethod
    def _find_place_candidate(
        text: str,
        candidates: Optional[Sequence[CandidateObject]],
        exclude_id: Optional[int] = None,
    ) -> Optional[CandidateObject]:
        if not candidates:
            return None
        container_map = {
            "盘": ("plate", "tray"),
            "托盘": ("tray", "plate"),
            "盒": ("box", "container"),
            "箱": ("box", "container"),
            "碗": ("bowl",),
            "容器": ("container", "box", "tray", "bowl", "plate"),
            "plate": ("plate",),
            "tray": ("tray",),
            "box": ("box",),
            "bowl": ("bowl",),
            "container": ("container",),
        }
        for kw, targets in container_map.items():
            if kw in text:
                for c in candidates:
                    if exclude_id is not None and c.candidate_id == exclude_id:
                        continue
                    lbl = c.label.lower()
                    if any(t in lbl for t in targets):
                        return c
        return None

    @staticmethod
    def _parse_relative_offset(text: str) -> Optional[Tuple[float, float, float]]:
        dist_m = 0.10
        m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|厘米|公分|mm|毫米|m|米)", text)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            if unit in ("cm", "厘米", "公分"):
                dist_m = val / 100.0
            elif unit in ("mm", "毫米"):
                dist_m = val / 1000.0
            else:
                dist_m = val
            dist_m = max(0.03, min(0.22, dist_m))
        if any(k in text for k in ("往左", "左边", "左侧", "left")):
            return (0.0, +dist_m, 0.0)
        if any(k in text for k in ("往右", "右边", "右侧", "right")):
            return (0.0, -dist_m, 0.0)
        if any(k in text for k in ("往前", "前面", "前方", "forward", "front")):
            return (+dist_m, 0.0, 0.0)
        if any(k in text for k in ("往后", "后面", "后方", "back")):
            return (-dist_m, 0.0, 0.0)
        return None

    def chat_plan(
        self,
        image: ImageInput,
        user_message: str,
        *,
        history: Optional[Sequence[ChatMessage]] = None,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        robot_status: Optional[Dict[str, Any]] = None,
        is_bgr: bool = True,
    ) -> ConversationalActionPlan:
        t0 = time.monotonic()
        msg = (user_message or "").strip()
        msg_l = msg.lower()
        holding = bool((robot_status or {}).get("holding", False))
        held_obj = (robot_status or {}).get("held_object") or "当前物体"

        # 1) Safety / utility commands
        if any(k in msg_l for k in ("安全归位", "归零", "停机", "safe home", "safe_home", "park")):
            return ConversationalActionPlan(
                action="safe_home",
                reply="好的，我将平滑返回安全归零停机位（safe_home），确认后立即执行。",
                requires_confirmation=True,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )
        if any(k in msg_l for k in ("准备位", "观察位", "回位", "ready", "reset pose")):
            return ConversationalActionPlan(
                action="move_ready",
                reply="好的，我将把机械臂移动回观察准备位（Ready Pose）。",
                requires_confirmation=True,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )
        if any(k in msg_l for k in ("松开", "松爪", "打开夹爪", "release", "open gripper")):
            return ConversationalActionPlan(
                action="release",
                reply="好的，我将在当前位置平滑张开夹爪释放物体，请确认下方安全。",
                requires_confirmation=True,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )

        # 2) Pure inspection / Q&A without robot motion
        has_action_verb = any(
            k in msg_l
            for k in ("抓", "拿", "夹", "放", "移", "pick", "grasp", "place", "put", "move", "轻一点", "重一点")
        )
        if not has_action_verb or any(
            k in msg_l for k in ("有什么", "看到", "介绍", "识别", "多少", "什么物体", "what do you see", "list", "status", "状态")
        ):
            if candidates:
                items = "、".join(f"[#{c.candidate_id}] {c.label}({c.confidence:.0%})" for c in candidates)
                reply = f"当前画面检测到 {len(candidates)} 个物体：{items}。你可以直接让我抓取或把某个物体放到指定容器中。"
            else:
                reply = "当前画面中暂未检测到目标物体。把物体放进视野后告诉我你想抓什么或放到哪里即可。"
            return ConversationalActionPlan(
                action="chat",
                reply=reply,
                requires_confirmation=False,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )

        # 3) Place-only when already holding an object and user says "放到..."
        wants_place = any(k in msg_l for k in ("放到", "放进", "放入", "摆到", "place", "put into", "put on", "drop into"))
        wants_pick = any(k in msg_l for k in ("抓", "拿", "夹", "把", "pick", "grasp", "take"))

        if holding and wants_place and not any(k in msg_l for k in ("抓", "拿", "pick", "grasp")):
            dest_cand = self._find_place_candidate(msg_l, candidates)
            rel_offset = None if dest_cand is not None else self._parse_relative_offset(msg_l)
            dest_name = dest_cand.label if dest_cand is not None else ("指定相对位置" if rel_offset else "容器")
            return ConversationalActionPlan(
                action="place",
                reply=f"当前夹爪正夹持着 {held_obj}，我规划将其平稳移动到 {dest_name} 上方并轻放释放。",
                requires_confirmation=True,
                place_candidate_id=dest_cand.candidate_id if dest_cand is not None else None,
                place_target_name=dest_name,
                place_offset_xyz_m=rel_offset,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )

        # 4) Grasp or Pick-and-Place (honoring follow-up force tweaks from multi-turn history!)
        # If the user says "再轻一点" / "更重一点", look back at the last user message for the object
        search_instr = msg
        if history and not any(k in msg_l for k in ("杯", "瓶", "积木", "香蕉", "草莓", "cup", "bottle", "block", "banana")):
            for prev in reversed(history):
                if prev.role == "user" and prev.content:
                    search_instr = f"{prev.content} {msg}"
                    break

        assessment = self.analyze_scene(
            image,
            search_instr,
            candidates=candidates,
            memory_entries=memory_entries,
            is_bgr=is_bgr,
        )
        if any(k in msg_l for k in ("更轻", "再轻", "轻一点", "lighter", "gentler")):
            assessment.force_multiplier = 0.80
        elif any(k in msg_l for k in ("更重", "再紧", "紧一点", "stronger", "firmer")):
            assessment.force_multiplier = 1.25

        if wants_place:
            dest_cand = self._find_place_candidate(msg_l, candidates, exclude_id=assessment.selected_candidate_id)
            rel_offset = None if dest_cand is not None else (self._parse_relative_offset(msg_l) or (0.0, 0.12, 0.0))
            dest_name = dest_cand.label if dest_cand is not None else f"偏移位({rel_offset[0]:+.2f},{rel_offset[1]:+.2f})m"
            return ConversationalActionPlan(
                action="pick_and_place",
                reply=(
                    f"好的，我计划采用 `{assessment.recommended_preset}` 力度与 `{assessment.grasp_strategy}` 策略抓取 "
                    f"「{assessment.target_name}」（预计 {assessment.estimated_weight_g:.0f}g，脆度 {assessment.fragility_score}/5），"
                    f"试抬防滑确认后再平稳放入「{dest_name}」。请确认执行。"
                ),
                requires_confirmation=True,
                assessment=assessment,
                place_candidate_id=dest_cand.candidate_id if dest_cand is not None else None,
                place_target_name=dest_name,
                place_offset_xyz_m=rel_offset,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )

        if wants_pick or True:
            return ConversationalActionPlan(
                action="grasp",
                reply=(
                    f"好的，我计划采用 `{assessment.recommended_preset}` 力度与 `{assessment.grasp_strategy}` 策略抓取 "
                    f"「{assessment.target_name}」（材质 {assessment.material}，脆度 {assessment.fragility_score}/5），"
                    f"并开启 2 cm 微抬防滑自适应。请确认执行。"
                ),
                requires_confirmation=True,
                assessment=assessment,
                raw_backend=self.name,
                raw_model=self.model,
                latency_s=time.monotonic() - t0,
            )

    def health_check(self) -> Tuple[bool, str]:
        return True, f"mock backend ready ({self.model})"
