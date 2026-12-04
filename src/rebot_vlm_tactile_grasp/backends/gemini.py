"""Google Gemini backend using the official `google-genai` Interactions API (`client.interactions.create`)."""

from __future__ import annotations

import time
from typing import Optional, Sequence, Tuple

from ..prompts import (
    CHAT_AGENT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_chat_turn_prompt,
    build_user_prompt,
)
from ..schemas import (
    CandidateObject,
    ChatMessage,
    ConversationalActionPlan,
    GraspMemoryEntry,
    PhysicalGraspAssessment,
    assessment_json_schema,
    conversational_plan_json_schema,
    extract_json_object,
)
from .base import ImageInput, VLMBackend, encode_image_to_jpeg_bytes, jpeg_bytes_to_b64


class GeminiBackend(VLMBackend):
    """Multimodal Gemini backend powered by `google-genai` (`interactions.create` + structured JSON schema)."""

    def _create_client(self):
        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "google-genai>=3.5.0 is required for the Gemini backend. "
                "Install with: pip install -U google-genai"
            ) from exc

        api_key = self.endpoint.resolve_api_key()
        if not api_key:
            env_name = self.endpoint.api_key_env or "GEMINI_API_KEY"
            raise RuntimeError(
                f"Gemini backend requires environment variable {env_name} (get one from Google AI Studio)."
            )
        return genai.Client(api_key=api_key)

    def analyze_scene(
        self,
        image: ImageInput,
        instruction: str,
        *,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        is_bgr: bool = True,
    ) -> PhysicalGraspAssessment:
        client = self._create_client()
        t0 = time.monotonic()

        jpeg_bytes = encode_image_to_jpeg_bytes(
            image,
            candidates=candidates,
            draw_som=self.draw_som_boxes,
            max_side=self.max_image_side,
            jpeg_quality=self.jpeg_quality,
            is_bgr=is_bgr,
        )
        image_b64 = jpeg_bytes_to_b64(jpeg_bytes)
        user_prompt = build_user_prompt(
            instruction,
            candidates=candidates,
            memory_entries=memory_entries,
            include_schema_hint=False,
        )

        interaction = client.interactions.create(
            model=self.endpoint.model,
            system_instruction=SYSTEM_PROMPT,
            input=[
                {"type": "text", "text": user_prompt},
                {
                    "type": "image",
                    "data": image_b64,
                    "mime_type": "image/jpeg",
                },
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": assessment_json_schema(),
            },
            store=False,
        )
        parsed = extract_json_object(interaction.output_text or "")
        return PhysicalGraspAssessment.from_dict(
            parsed,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=time.monotonic() - t0,
        )

    def chat_plan(
        self,
        image: ImageInput,
        user_message: str,
        *,
        history: Optional[Sequence[ChatMessage]] = None,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        robot_status: Optional[dict] = None,
        is_bgr: bool = True,
    ) -> ConversationalActionPlan:
        client = self._create_client()
        t0 = time.monotonic()

        jpeg_bytes = encode_image_to_jpeg_bytes(
            image,
            candidates=candidates,
            draw_som=self.draw_som_boxes,
            max_side=self.max_image_side,
            jpeg_quality=self.jpeg_quality,
            is_bgr=is_bgr,
        )
        image_b64 = jpeg_bytes_to_b64(jpeg_bytes)
        hist_lines = []
        for turn in list(history or [])[-10:]:
            if turn.role in ("user", "assistant") and turn.content:
                prefix = "Operator" if turn.role == "user" else "Assistant"
                hist_lines.append(f"{prefix}: {turn.content}")
        hist_block = ("Recent conversation history:\n" + "\n".join(hist_lines) + "\n\n") if hist_lines else ""
        user_prompt = hist_block + build_chat_turn_prompt(
            user_message,
            candidates=candidates,
            memory_entries=memory_entries,
            robot_status=robot_status,
            include_schema_hint=False,
        )

        interaction = client.interactions.create(
            model=self.endpoint.model,
            system_instruction=CHAT_AGENT_SYSTEM_PROMPT,
            input=[
                {"type": "text", "text": user_prompt},
                {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": conversational_plan_json_schema(),
            },
            store=False,
        )
        parsed = extract_json_object(interaction.output_text or "")
        return ConversationalActionPlan.from_dict(
            parsed,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=time.monotonic() - t0,
        )

    def health_check(self) -> Tuple[bool, str]:
        api_key = self.endpoint.resolve_api_key()
        if not api_key:
            env_name = self.endpoint.api_key_env or "GEMINI_API_KEY"
            return False, f"Missing env var {env_name}"
        try:
            from google import genai  # type: ignore  # noqa: F401
        except ImportError:
            return False, "Package `google-genai` not installed (`pip install -U google-genai`)"
        return True, f"gemini ready (model={self.model}, API key present)"
