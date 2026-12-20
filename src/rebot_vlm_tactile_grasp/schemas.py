"""Structured data schemas & strict JSON validation for VLM-guided tactile grasping."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

VALID_PRESETS: Tuple[str, ...] = (
    "ultra_fragile",
    "fragile",
    "soft",
    "standard",
    "heavy",
    "firm",
)

VALID_STIFFNESS: Tuple[str, ...] = ("very_soft", "soft", "medium", "rigid")
VALID_FRICTION: Tuple[str, ...] = ("slippery", "normal", "grippy")
VALID_STRATEGIES: Tuple[str, ...] = ("top_down", "upright_side_grasp")
VALID_ACTIONS: Tuple[str, ...] = (
    "chat",
    "grasp",
    "pick_and_place",
    "place",
    "release",
    "move_ready",
    "safe_home",
)


@dataclass(frozen=True)
class CandidateObject:
    """One visual candidate object detected in the workspace (e.g. from YOLOE + RGB-D)."""

    candidate_id: int
    label: str
    confidence: float = 1.0
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    width_cm: Optional[float] = None
    depth_cm: Optional[float] = None
    height_cm: Optional[float] = None
    center_xyz_m: Optional[Tuple[float, float, float]] = None

    def format_prompt_line(self) -> str:
        dims = []
        if self.width_cm is not None:
            dims.append(f"W={self.width_cm:.1f}cm")
        if self.depth_cm is not None:
            dims.append(f"D={self.depth_cm:.1f}cm")
        if self.height_cm is not None:
            dims.append(f"H={self.height_cm:.1f}cm")
        dim_str = f" dims=({', '.join(dims)})" if dims else ""
        return f"[#{self.candidate_id}] label='{self.label}' conf={self.confidence:.2f}{dim_str}"


@dataclass
class PhysicalGraspAssessment:
    """Structured physical-property inference returned by a VLM backend."""

    target_name: str
    material: str = "unknown"
    selected_candidate_id: Optional[int] = None
    fragility_score: int = 3                      # 1 (indestructible) .. 5 (extremely fragile/crushable)
    estimated_stiffness: str = "medium"           # very_soft | soft | medium | rigid
    surface_friction: str = "normal"              # slippery | normal | grippy
    estimated_weight_g: float = 150.0             # Rough mass estimate in grams
    contents_uncertain: bool = True               # True for opaque bottles/boxes/cups whose fill level is unknown
    recommended_preset: str = "standard"          # ultra_fragile | fragile | soft | standard | heavy | firm
    force_multiplier: float = 1.0                 # Fine multiplier around recommended_preset (clamped safely)
    grasp_strategy: str = "top_down"              # top_down | upright_side_grasp
    reasoning: str = ""
    confidence: float = 0.8
    raw_backend: str = ""
    raw_model: str = ""
    latency_s: float = 0.0

    def __post_init__(self) -> None:
        self.target_name = str(self.target_name or "object").strip()
        self.material = str(self.material or "unknown").strip()
        if self.selected_candidate_id is not None:
            try:
                self.selected_candidate_id = int(self.selected_candidate_id)
            except (TypeError, ValueError):
                m_id = re.search(r"-?\d+", str(self.selected_candidate_id))
                self.selected_candidate_id = int(m_id.group(0)) if m_id else None

        # Robust fragility_score parsing (handles int, "4/5", or descriptive strings like "soft"/"fragile")
        raw_frag = self.fragility_score
        try:
            self.fragility_score = max(1, min(5, int(round(float(raw_frag)))))
        except (TypeError, ValueError):
            s_frag = str(raw_frag or "").strip().lower()
            m_num = re.search(r"\d+(?:\.\d+)?", s_frag)
            if m_num:
                self.fragility_score = max(1, min(5, int(round(float(m_num.group(0))))))
            elif any(k in s_frag for k in ("ultra", "extreme", "very_fragile", "crush")):
                self.fragility_score = 5
            elif any(k in s_frag for k in ("fragile", "high", "delicate", "thin")):
                self.fragility_score = 4
            elif any(k in s_frag for k in ("soft", "medium", "moderate")):
                self.fragility_score = 3
            elif any(k in s_frag for k in ("rigid", "sturdy", "hard", "low")):
                self.fragility_score = 2
            else:
                self.fragility_score = 3

        stiff_norm = str(self.estimated_stiffness or "medium").strip().lower()
        if stiff_norm not in VALID_STIFFNESS:
            stiff_norm = "soft" if "soft" in stiff_norm else ("rigid" if "rigid" in stiff_norm or "hard" in stiff_norm else "medium")
        self.estimated_stiffness = stiff_norm

        fric_norm = str(self.surface_friction or "normal").strip().lower()
        if fric_norm not in VALID_FRICTION:
            fric_norm = "slippery" if "slip" in fric_norm or "smooth" in fric_norm else ("grippy" if "grip" in fric_norm or "rough" in fric_norm else "normal")
        self.surface_friction = fric_norm

        try:
            self.estimated_weight_g = max(1.0, min(5000.0, float(self.estimated_weight_g)))
        except (TypeError, ValueError):
            m_w = re.search(r"\d+(?:\.\d+)?", str(self.estimated_weight_g or ""))
            self.estimated_weight_g = max(1.0, min(5000.0, float(m_w.group(0)))) if m_w else 150.0

        self.contents_uncertain = bool(self.contents_uncertain)
        preset_norm = str(self.recommended_preset or "standard").strip().lower()
        self.recommended_preset = preset_norm if preset_norm in VALID_PRESETS else "standard"
        try:
            self.force_multiplier = float(self.force_multiplier)
        except (TypeError, ValueError):
            m_fm = re.search(r"\d+(?:\.\d+)?", str(self.force_multiplier or ""))
            self.force_multiplier = float(m_fm.group(0)) if m_fm else 1.0

        strat_norm = str(self.grasp_strategy or "top_down").strip().lower()
        self.grasp_strategy = strat_norm if strat_norm in VALID_STRATEGIES else "top_down"

        try:
            conf_val = float(self.confidence)
        except (TypeError, ValueError):
            s_c = str(self.confidence or "").strip().lower()
            m_c = re.search(r"\d+(?:\.\d+)?", s_c)
            if m_c:
                conf_val = float(m_c.group(0))
                if conf_val > 1.0:
                    conf_val /= 100.0
            elif "high" in s_c:
                conf_val = 0.9
            elif "low" in s_c:
                conf_val = 0.45
            else:
                conf_val = 0.8
        self.confidence = max(0.0, min(1.0, conf_val))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        raw_backend: str = "",
        raw_model: str = "",
        latency_s: float = 0.0,
    ) -> "PhysicalGraspAssessment":
        return cls(
            target_name=str(data.get("target_name", "object")),
            material=str(data.get("material", "unknown")),
            selected_candidate_id=data.get("selected_candidate_id"),
            fragility_score=data.get("fragility_score", 3),
            estimated_stiffness=str(data.get("estimated_stiffness", "medium")),
            surface_friction=str(data.get("surface_friction", "normal")),
            estimated_weight_g=data.get("estimated_weight_g", 150.0),
            contents_uncertain=data.get("contents_uncertain", True),
            recommended_preset=str(data.get("recommended_preset", "standard")),
            force_multiplier=data.get("force_multiplier", 1.0),
            grasp_strategy=str(data.get("grasp_strategy", "top_down")),
            reasoning=str(data.get("reasoning", "")),
            confidence=data.get("confidence", 0.8),
            raw_backend=raw_backend,
            raw_model=raw_model,
            latency_s=latency_s,
        )


def assessment_json_schema() -> Dict[str, Any]:
    """Strict JSON Schema compatible with OpenAI-compatible servers, DashScope, and Gemini Interactions API."""
    return {
        "type": "object",
        "properties": {
            "selected_candidate_id": {
                "type": ["integer", "null"],
                "description": "ID of the chosen numbered candidate box [#id] matching the instruction, or null if no candidate list was supplied.",
            },
            "target_name": {
                "type": "string",
                "description": "Concise canonical name of the target object (e.g. 'paper coffee cup', 'plastic water bottle', 'strawberry').",
            },
            "material": {
                "type": "string",
                "description": "Primary surface/body material (e.g. 'thin paper', 'soft fruit', 'PET plastic', 'ceramic', 'metal', 'wood').",
            },
            "fragility_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "1=very sturdy/rigid, 2=sturdy, 3=moderate, 4=fragile/deformable (paper cup, egg), 5=extremely crushable (strawberry, tofu).",
            },
            "estimated_stiffness": {
                "type": "string",
                "enum": list(VALID_STIFFNESS),
                "description": "Expected mechanical stiffness under parallel gripper squeeze.",
            },
            "surface_friction": {
                "type": "string",
                "enum": list(VALID_FRICTION),
                "description": "Expected surface slipperiness against PU soft gripper pads.",
            },
            "estimated_weight_g": {
                "type": "number",
                "minimum": 1,
                "maximum": 5000,
                "description": "Estimated object weight in grams.",
            },
            "contents_uncertain": {
                "type": "boolean",
                "description": "True if the object is an opaque container/cup/bottle/box whose internal weight cannot be seen with certainty.",
            },
            "recommended_preset": {
                "type": "string",
                "enum": list(VALID_PRESETS),
                "description": (
                    "Initial 6-level tactile force preset: "
                    "ultra_fragile(L1: strawberry/tofu), fragile(L2: empty paper cup/egg), "
                    "soft(L3: banana/sponge/bread), standard(L4: block/empty bottle/daily item), "
                    "heavy(L5: ceramic mug/half-full bottle), firm(L6: full heavy bottle/metal tool)."
                ),
            },
            "force_multiplier": {
                "type": "number",
                "minimum": 0.7,
                "maximum": 1.35,
                "description": "Fine continuous scale factor around recommended_preset (default 1.0).",
            },
            "grasp_strategy": {
                "type": "string",
                "enum": list(VALID_STRATEGIES),
                "description": "Use 'upright_side_grasp' for upright open-top hollow cups/mugs/cylinders; otherwise 'top_down'.",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence in visual recognition and physical property estimate.",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief 1-2 sentence physical justification for preset and grasp strategy.",
            },
        },
        "required": [
            "selected_candidate_id",
            "target_name",
            "material",
            "fragility_score",
            "estimated_stiffness",
            "surface_friction",
            "estimated_weight_g",
            "contents_uncertain",
            "recommended_preset",
            "force_multiplier",
            "grasp_strategy",
            "confidence",
            "reasoning",
        ],
        "additionalProperties": False,
    }


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from VLM output (strips `<think>...</think>` and markdown code fences)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("VLM returned empty output")

    # Strip Qwen3-style <think>...</think> reasoning blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Strip ```json ... ``` markdown fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost balanced {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from VLM output: {text[:240]!r}")


@dataclass
class ForcePolicyPlan:
    """Actionable tactile & grasp execution plan synthesized from VLM + memory + safety clamps."""

    preset_name: str
    grasp_strategy: str
    target_force: float
    max_peak_taxel: float
    max_hold_force: float
    max_torque_nm: float
    kp_scale: float
    fine_step_mm: float
    enable_test_lift: bool
    test_lift_distance_m: float
    test_lift_duration_s: float
    test_lift_observe_s: float
    test_lift_max_escalations: int
    memory_applied: bool = False
    notes: List[str] = field(default_factory=list)
    stepless_auto: bool = False
    grasp_prior_summary: Optional[Dict[str, Any]] = None
    gravity_feedforward_enabled: bool = True


@dataclass
class GraspMemoryEntry:
    """Single real-world tactile grasp lesson persisted to `GraspMemoryStore`."""

    timestamp: str
    object_key: str
    target_name: str
    material: str
    initial_preset: str
    final_preset: str
    grasp_strategy: str
    success: bool
    final_force: float
    peak_taxel: float
    measured_stiffness_adc_per_mm: Optional[float] = None
    measured_stiffness_class: str = "unknown"
    slipped: bool = False
    escalations: int = 0
    overshoot_releases: int = 0
    final_force_n: Optional[float] = None
    measured_weight_n: Optional[float] = None
    buckling_detected: bool = False
    firmness_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GraspMemoryEntry":
        return cls(
            timestamp=str(data.get("timestamp", "")),
            object_key=str(data.get("object_key", "")),
            target_name=str(data.get("target_name", "")),
            material=str(data.get("material", "unknown")),
            initial_preset=str(data.get("initial_preset", "standard")),
            final_preset=str(data.get("final_preset", "standard")),
            grasp_strategy=str(data.get("grasp_strategy", "top_down")),
            success=bool(data.get("success", False)),
            final_force=float(data.get("final_force", 0.0)),
            peak_taxel=float(data.get("peak_taxel", 0.0)),
            measured_stiffness_adc_per_mm=(
                float(data["measured_stiffness_adc_per_mm"])
                if data.get("measured_stiffness_adc_per_mm") is not None
                else None
            ),
            measured_stiffness_class=str(data.get("measured_stiffness_class", "unknown")),
            slipped=bool(data.get("slipped", False)),
            escalations=int(data.get("escalations", 0)),
            overshoot_releases=int(data.get("overshoot_releases", 0)),
            final_force_n=(
                float(data["final_force_n"]) if data.get("final_force_n") is not None else None
            ),
            measured_weight_n=(
                float(data["measured_weight_n"]) if data.get("measured_weight_n") is not None else None
            ),
            buckling_detected=bool(data.get("buckling_detected", False)),
            firmness_score=(
                float(data["firmness_score"]) if data.get("firmness_score") is not None else None
            ),
        )


@dataclass
class ChatMessage:
    """Single user or assistant turn in a multi-turn VLM robot control conversation."""

    role: str
    content: str
    timestamp: str = ""

    def __post_init__(self) -> None:
        role_norm = str(self.role or "user").strip().lower()
        self.role = role_norm if role_norm in ("user", "assistant", "system") else "user"
        self.content = str(self.content or "").strip()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationalActionPlan:
    """Structured multi-turn VLM response combining natural dialogue with an executable robot action."""

    action: str = "chat"
    reply: str = ""
    requires_confirmation: bool = False
    assessment: Optional[PhysicalGraspAssessment] = None
    place_candidate_id: Optional[int] = None
    place_target_name: Optional[str] = None
    place_offset_xyz_m: Optional[Tuple[float, float, float]] = None
    raw_backend: str = ""
    raw_model: str = ""
    latency_s: float = 0.0

    def __post_init__(self) -> None:
        act = str(self.action or "chat").strip().lower()
        self.action = act if act in VALID_ACTIONS else "chat"
        self.reply = str(self.reply or "").strip()
        self.requires_confirmation = self.action != "chat"
        if self.place_candidate_id is not None:
            try:
                self.place_candidate_id = int(self.place_candidate_id)
            except (TypeError, ValueError):
                self.place_candidate_id = None
        if self.place_target_name is not None:
            s = str(self.place_target_name).strip()
            self.place_target_name = s if s else None
        if self.place_offset_xyz_m is not None:
            try:
                vals = [float(v) for v in self.place_offset_xyz_m]
                if len(vals) == 3:
                    self.place_offset_xyz_m = (
                        max(-0.25, min(0.25, vals[0])),
                        max(-0.25, min(0.25, vals[1])),
                        max(-0.15, min(0.20, vals[2])),
                    )
                else:
                    self.place_offset_xyz_m = None
            except (TypeError, ValueError):
                self.place_offset_xyz_m = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.assessment is not None:
            d["assessment"] = self.assessment.to_dict()
        return d

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        raw_backend: str = "",
        raw_model: str = "",
        latency_s: float = 0.0,
    ) -> "ConversationalActionPlan":
        action = str(data.get("action", "chat")).strip().lower()
        if action not in VALID_ACTIONS:
            action = "chat"

        assessment: Optional[PhysicalGraspAssessment] = None
        if action in ("grasp", "pick_and_place"):
            src = data.get("grasp_assessment") if isinstance(data.get("grasp_assessment"), Mapping) else data
            assessment = PhysicalGraspAssessment.from_dict(
                src,
                raw_backend=raw_backend,
                raw_model=raw_model,
                latency_s=latency_s,
            )

        offset_raw = data.get("place_offset_xyz_m")
        offset_tuple: Optional[Tuple[float, float, float]] = None
        if isinstance(offset_raw, (list, tuple)) and len(offset_raw) == 3:
            try:
                offset_tuple = (float(offset_raw[0]), float(offset_raw[1]), float(offset_raw[2]))
            except (TypeError, ValueError):
                offset_tuple = None

        return cls(
            action=action,
            reply=str(data.get("reply") or (assessment.reasoning if assessment else "") or "已收到指令。"),
            requires_confirmation=(action != "chat"),
            assessment=assessment,
            place_candidate_id=data.get("place_candidate_id"),
            place_target_name=data.get("place_target_name"),
            place_offset_xyz_m=offset_tuple,
            raw_backend=raw_backend,
            raw_model=raw_model,
            latency_s=latency_s,
        )


def conversational_plan_json_schema() -> Dict[str, Any]:
    """Strict JSON schema for multi-turn VLM robot dialogue + pick/place/control action planning."""
    base_props = dict(assessment_json_schema()["properties"])
    props: Dict[str, Any] = {
        "action": {
            "type": "string",
            "enum": list(VALID_ACTIONS),
            "description": (
                "Choose 'chat' for Q&A / scene inspection with no robot motion; "
                "'grasp' to pick up an object and hold it; "
                "'pick_and_place' to pick a target object and place it into a destination container or offset; "
                "'place' to place the currently held object onto a destination container or offset; "
                "'release' to open the gripper; 'move_ready' to return to observation pose; "
                "'safe_home' to park safely."
            ),
        },
        "reply": {
            "type": "string",
            "description": "Natural, concise reply to the user (in Chinese when user speaks Chinese).",
        },
        "place_candidate_id": {
            "type": ["integer", "null"],
            "description": "Candidate [#id] of the destination container/plate/box for 'pick_and_place' or 'place', or null.",
        },
        "place_target_name": {
            "type": ["string", "null"],
            "description": "Name of destination container or location (e.g. 'silver plate', 'box'), or null.",
        },
        "place_offset_xyz_m": {
            "type": ["array", "null"],
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "Optional relative placement offset [dx, dy, dz] in robot base frame meters (+X forward, +Y left, +Z up).",
        },
    }
    props.update(base_props)
    return {
        "type": "object",
        "properties": props,
        "required": ["action", "reply"],
        "additionalProperties": False,
    }
