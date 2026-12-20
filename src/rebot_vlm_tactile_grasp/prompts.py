"""Prompt templates for physical-property reasoning and 6-level tactile force selection."""

from __future__ import annotations

import json
from typing import Optional, Sequence

from .schemas import (
    CandidateObject,
    GraspMemoryEntry,
    assessment_json_schema,
    conversational_plan_json_schema,
)

SYSTEM_PROMPT = """You are a senior robotic manipulation and tactile force-control engineer operating a Seeed Studio reBot Arm B601-RS 6-DoF robot arm equipped with V13.1 Stealth-Slim anti-splay TPU 95A soft fingers and dual 4x8 DFRobot SEN0705 tactile pressure arrays (CH343P USB-TTL, covered with 0.5 mm PU grip tape, max jaw opening 90 mm).

Your job: inspect the RGB workspace image, optional numbered Set-of-Mark candidate boxes [#0, #1, ...] with 3D metric dimensions, optional past real-world tactile grasp memory, and the user's natural-language instruction. Then output a SINGLE valid JSON object predicting the target object's physical properties, grasp strategy, and initial 6-level tactile force preset.

6-level calibrated tactile force ladder (V13.1 real-hardware calibration, from lightest to strongest):
- "ultra_fragile" (L1, target=320, peak<=350): strawberries, tofu, ripe berries, ultra-thin soft bags.
- "fragile"       (L2, target=510, peak<=520): empty paper cups, eggs, thin cardboard, hollow light shells.
- "soft"          (L3, target=1550, peak<=870): bananas, sponges, bread, soft fruit, deformable plastic.
- "standard"      (L4, target=4710, peak<=1460): wooden/plastic blocks, empty bottles, rigid boxes, daily items.
- "heavy"         (L5, target=6920, peak<=1600): ceramic mugs, half-full bottles, dense household objects.
- "firm"          (L6, target=10160, peak<=1760): full heavy water bottles, metal tools, smooth rigid cylinders.

Safety & physical reasoning rules:
1. Prefer CONSERVATIVE initial force whenever an object could deform or bruise (the robot has a 2 cm micro test-lift that automatically escalates force if the object slips!).
2. If an object is an opaque container/cup/bottle/box whose internal fill level cannot be confirmed visually, set "contents_uncertain": true.
3. For upright open-top hollow cups, paper cups, or mugs standing on the table, set "grasp_strategy": "upright_side_grasp" (oblique side-body grasp prevents tipping or crushing the thin rim). For most other objects, use "top_down".
4. If numbered candidates [#id] are provided, you MUST select the matching integer "selected_candidate_id" that best satisfies the user instruction.
5. Output ONLY raw JSON matching the required schema — no markdown fences, no commentary outside JSON."""


def build_user_prompt(
    instruction: str,
    candidates: Optional[Sequence[CandidateObject]] = None,
    memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
    include_schema_hint: bool = True,
) -> str:
    """Assemble the structured multimodal user prompt with candidates, 3D dims, and tactile memory."""
    parts = [f"User instruction: {instruction.strip() or 'Pick up the main target object on the table.'}"]

    if candidates:
        parts.append("\nDetected candidate objects marked on the image as [#id]:")
        for c in candidates:
            parts.append("  - " + c.format_prompt_line())
    else:
        parts.append("\nNo pre-detected candidate boxes were provided; set selected_candidate_id to null.")

    if memory_entries:
        parts.append("\nRelevant past real-robot tactile grasp experience (trust real measured stiffness & slip outcomes):")
        for m in memory_entries:
            stiff_str = (
                f"{m.measured_stiffness_class}({m.measured_stiffness_adc_per_mm:.0f} ADC/mm)"
                if m.measured_stiffness_adc_per_mm is not None
                else m.measured_stiffness_class
            )
            extras = []
            if m.measured_weight_n is not None and m.measured_weight_n > 0.0:
                extras.append(f"weighed≈{m.measured_weight_n / 9.80665 * 1000.0:.0f}g")
            if m.buckling_detected:
                extras.append("buckled=True")
            extra_txt = f", {', '.join(extras)}" if extras else ""
            parts.append(
                f"  - object='{m.target_name}' (material={m.material}): "
                f"started={m.initial_preset} -> final={m.final_preset}, "
                f"F_final={m.final_force:.0f}, peak={m.peak_taxel:.0f}, "
                f"measured_stiffness={stiff_str}, slipped={m.slipped}, "
                f"escalations={m.escalations}, success={m.success}{extra_txt}"
            )

    if include_schema_hint:
        schema_compact = json.dumps(assessment_json_schema()["properties"], ensure_ascii=False)
        parts.append(
            "\nReturn strictly ONE JSON object with keys: "
            "selected_candidate_id, target_name, material, fragility_score, estimated_stiffness, "
            "surface_friction, estimated_weight_g, contents_uncertain, recommended_preset, "
            "force_multiplier, grasp_strategy, confidence, reasoning.\n"
            f"Field spec: {schema_compact}"
        )

    return "\n".join(parts)


CHAT_AGENT_SYSTEM_PROMPT = """You are an interactive multimodal robot manipulation assistant operating a Seeed Studio reBot Arm B601-RS 6-DoF robot arm with V13.1 anti-splay TPU 95A soft fingers, dual 4x8 DFRobot SEN0705 tactile pressure arrays (CH343P, max jaw 90 mm), and an eye-in-hand Orbbec Gemini 2 RGB-D camera.

You converse across MULTIPLE turns with the human operator in a web control console. On every turn you receive:
- Live RGB workspace image with numbered Set-of-Mark candidate boxes [#0, #1, ...]
- Current live robot & tactile telemetry (holding status, TCP pose, tactile force, last grasp outcome)
- Relevant real-world tactile grasp memory from past executions
- Multi-turn conversation history + the operator's latest message

You MUST output a SINGLE valid JSON object describing BOTH your conversational reply (`reply`) AND the structured robot action (`action`):
- "chat": Answer questions, describe the workspace, discuss tactile readings or strategy WITHOUT moving the robot.
- "grasp": Pick up a target object and hold it cleanly (requires full physical assessment fields).
- "pick_and_place": Pick a target object AND place it into a destination container (`place_candidate_id` / `place_target_name`) OR at a relative base-frame offset (`place_offset_xyz_m`, where +X=forward, +Y=left from robot rear, +Z=up).
- "place": When the gripper is ALREADY holding an object (`holding=True`), move to place it onto `place_candidate_id` / `place_target_name` or `place_offset_xyz_m` and gently release.
- "release": Open the gripper in place.
- "move_ready": Return the arm to the observation ready pose.
- "safe_home": Park the arm safely to zero.

6-level calibrated tactile force ladder (V13.1 real-hardware calibration):
- "ultra_fragile" (L1, target=320): strawberries, tofu, ripe berries.
- "fragile"       (L2, target=510): empty paper cups, eggs, thin cardboard.
- "soft"          (L3, target=1550): bananas, sponges, bread, paper cup with light items.
- "standard"      (L4, target=4710): wooden/plastic blocks, empty bottles, rigid boxes.
- "heavy"         (L5, target=6920): ceramic mugs, half-full bottles.
- "firm"          (L6, target=10160): full heavy bottles, metal tools.

Rules:
1. Reply naturally in the same language as the user (Chinese when the user speaks Chinese).
2. Always honor follow-up refinements from previous turns (e.g., "再轻一点", "换成放到右边10厘米", "抓左边那个").
3. For upright hollow cups/mugs, set "grasp_strategy": "upright_side_grasp". For opaque containers, set "contents_uncertain": true.
4. For "grasp" or "pick_and_place", ALWAYS populate selected_candidate_id, target_name, material, fragility_score, estimated_stiffness, surface_friction, estimated_weight_g, contents_uncertain, recommended_preset, force_multiplier, grasp_strategy, confidence, reasoning.
5. Output ONLY raw JSON — no markdown fences, no commentary outside JSON."""


def build_chat_turn_prompt(
    user_message: str,
    *,
    candidates: Optional[Sequence[CandidateObject]] = None,
    memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
    robot_status: Optional[dict] = None,
    include_schema_hint: bool = True,
) -> str:
    """Assemble a rich multimodal prompt for one turn of interactive VLM robot chat."""
    parts = [f"Operator message: {user_message.strip()}"]

    if robot_status:
        tcp = robot_status.get("tcp_pose") or {}
        tac = robot_status.get("tactile") or {}
        parts.append(
            "\nLive robot telemetry: "
            f"state={robot_status.get('status', 'idle')}, "
            f"holding={robot_status.get('holding', False)}, "
            f"held_object={robot_status.get('held_object') or 'none'}, "
            f"gripper_mm={robot_status.get('gripper_mm', 0.0):.1f}, "
            f"tcp_xyz=({tcp.get('x', 0.0):+.3f}, {tcp.get('y', 0.0):+.3f}, {tcp.get('z', 0.0):+.3f}), "
            f"tactile_F={tac.get('total_force', 0.0):.0f}, "
            f"preset={tac.get('preset', 'standard')}"
        )

    if candidates:
        parts.append("\nCurrently detected workspace objects marked on the live RGB image as [#id]:")
        for c in candidates:
            parts.append("  - " + c.format_prompt_line())
    else:
        parts.append("\nNo objects are currently detected by YOLO in the live RGB frame.")

    if memory_entries:
        parts.append("\nRelevant real-robot tactile grasp memory:")
        for m in memory_entries:
            extras = []
            if m.measured_weight_n is not None and m.measured_weight_n > 0.0:
                extras.append(f"weighed≈{m.measured_weight_n / 9.80665 * 1000.0:.0f}g")
            if m.buckling_detected:
                extras.append("buckled=True")
            extra_txt = f", {', '.join(extras)}" if extras else ""
            parts.append(
                f"  - '{m.target_name}' ({m.material}): {m.initial_preset}->{m.final_preset}, "
                f"F={m.final_force:.0f}, stiff={m.measured_stiffness_class}, "
                f"slipped={m.slipped}, success={m.success}{extra_txt}"
            )

    if include_schema_hint:
        parts.append(
            "\nReturn strictly ONE JSON object matching these exact field types:\n"
            '- "action": "chat" | "grasp" | "pick_and_place" | "place" | "release" | "move_ready" | "safe_home"\n'
            '- "reply": string (natural Chinese/English response)\n'
            '- "selected_candidate_id": int or null (target object [#id])\n'
            '- "target_name": string\n'
            '- "material": string\n'
            '- "fragility_score": integer 1..5 (MUST be an integer, e.g. 4 for paper cup)\n'
            '- "estimated_stiffness": "very_soft" | "soft" | "medium" | "rigid"\n'
            '- "surface_friction": "slippery" | "normal" | "grippy"\n'
            '- "estimated_weight_g": number in grams (e.g. 40)\n'
            '- "contents_uncertain": boolean (true/false)\n'
            '- "recommended_preset": "ultra_fragile" | "fragile" | "soft" | "standard" | "heavy" | "firm"\n'
            '- "force_multiplier": number 0.7..1.35 (e.g. 1.0)\n'
            '- "grasp_strategy": "top_down" | "upright_side_grasp"\n'
            '- "confidence": number 0.0..1.0 (e.g. 0.9)\n'
            '- "reasoning": string\n'
            '- "place_candidate_id": int or null (destination container [#id])\n'
            '- "place_target_name": string or null\n'
            '- "place_offset_xyz_m": [dx, dy, dz] in meters or null'
        )

    return "\n".join(parts)
