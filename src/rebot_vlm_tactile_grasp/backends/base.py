"""Base VLM backend interface and image preprocessing / Set-of-Mark box overlay helpers."""

from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..config import BackendEndpointConfig
from ..schemas import (
    CandidateObject,
    ChatMessage,
    ConversationalActionPlan,
    GraspMemoryEntry,
    PhysicalGraspAssessment,
)

ImageInput = Union[np.ndarray, bytes, str, Path]


def draw_som_candidates(
    bgr_image: np.ndarray,
    candidates: Sequence[CandidateObject],
) -> np.ndarray:
    """Draw clean numbered Set-of-Mark bounding boxes `[#0]`, `[#1]`, ... onto a copy of a BGR frame."""
    annotated = bgr_image.copy()
    if not candidates:
        return annotated
    try:
        import cv2  # type: ignore
    except ImportError:
        return annotated

    palette = [
        (40, 220, 80),
        (255, 160, 40),
        (60, 120, 255),
        (220, 80, 220),
        (50, 220, 220),
        (120, 255, 180),
    ]
    h, w = annotated.shape[:2]
    for idx, c in enumerate(candidates):
        if c.bbox_xyxy is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in c.bbox_xyxy]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        color = palette[idx % len(palette)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"#{c.candidate_id} {c.label}"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty1 = max(0, y1 - th - baseline - 6)
        ty2 = ty1 + th + baseline + 6
        tx2 = min(w - 1, x1 + tw + 8)
        cv2.rectangle(annotated, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            annotated,
            tag,
            (x1 + 4, ty2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return annotated


def encode_image_to_jpeg_bytes(
    image: ImageInput,
    *,
    candidates: Optional[Sequence[CandidateObject]] = None,
    draw_som: bool = True,
    max_side: int = 768,
    jpeg_quality: int = 88,
    is_bgr: bool = True,
) -> bytes:
    """Normalize an image (numpy BGR/RGB array, file path, or raw bytes) to resized JPEG bytes."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        raw_bytes = path.read_bytes()
        if not (draw_som and candidates) and max_side <= 0:
            return raw_bytes
        try:
            import cv2  # type: ignore

            arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is not None:
                return encode_image_to_jpeg_bytes(
                    arr,
                    candidates=candidates,
                    draw_som=draw_som,
                    max_side=max_side,
                    jpeg_quality=jpeg_quality,
                    is_bgr=True,
                )
        except ImportError:
            pass
        return raw_bytes

    if isinstance(image, (bytes, bytearray)):
        return bytes(image)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        bgr = arr if is_bgr else arr[:, :, ::-1].copy()
        if draw_som and candidates:
            bgr = draw_som_candidates(bgr, candidates)

        h, w = bgr.shape[:2]
        if max_side > 0 and max(h, w) > max_side:
            scale = float(max_side) / float(max(h, w))
            new_w = max(16, int(round(w * scale)))
            new_h = max(16, int(round(h * scale)))
            try:
                import cv2  # type: ignore

                bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            except ImportError:
                from PIL import Image  # type: ignore

                pil_img = Image.fromarray(bgr[:, :, ::-1]).resize((new_w, new_h))
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=int(jpeg_quality))
                return buf.getvalue()

        try:
            import cv2  # type: ignore

            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError("cv2.imencode('.jpg') failed")
            return encoded.tobytes()
        except ImportError:
            from PIL import Image  # type: ignore

            buf = io.BytesIO()
            Image.fromarray(bgr[:, :, ::-1]).save(buf, format="JPEG", quality=int(jpeg_quality))
            return buf.getvalue()

    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def jpeg_bytes_to_b64(jpeg_bytes: bytes) -> str:
    return base64.b64encode(jpeg_bytes).decode("ascii")


class VLMBackend(ABC):
    """Abstract interface implemented by Local Qwen3-VL, DashScope Qwen-VL, Gemini, and Mock."""

    def __init__(
        self,
        endpoint: BackendEndpointConfig,
        *,
        timeout_s: float = 45.0,
        temperature: float = 0.1,
        max_tokens: int = 700,
        max_image_side: int = 768,
        jpeg_quality: int = 88,
        draw_som_boxes: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_image_side = int(max_image_side)
        self.jpeg_quality = int(jpeg_quality)
        self.draw_som_boxes = bool(draw_som_boxes)

    @property
    def name(self) -> str:
        return self.endpoint.name

    @property
    def model(self) -> str:
        return self.endpoint.model

    @abstractmethod
    def analyze_scene(
        self,
        image: ImageInput,
        instruction: str,
        *,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        is_bgr: bool = True,
    ) -> PhysicalGraspAssessment:
        """Inspect scene image + instruction and return structured physical grasp properties."""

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
        """Multi-turn multimodal dialogue + action planning (fallback wraps `analyze_scene`)."""
        del history, robot_status
        assessment = self.analyze_scene(
            image,
            user_message,
            candidates=candidates,
            memory_entries=memory_entries,
            is_bgr=is_bgr,
        )
        return ConversationalActionPlan(
            action="grasp",
            reply=assessment.reasoning or f"准备抓取 {assessment.target_name}（预设 {assessment.recommended_preset}）。",
            requires_confirmation=True,
            assessment=assessment,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=assessment.latency_s,
        )

    def health_check(self) -> Tuple[bool, str]:
        """Verify backend reachability / credentials without executing a full grasp."""
        return True, f"{self.name} ({self.model}) ready"
