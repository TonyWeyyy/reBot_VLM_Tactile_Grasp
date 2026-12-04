"""VLM backend factory supporting 1-line switching across local Qwen3-VL, DashScope, Gemini, and Mock."""

from __future__ import annotations

from typing import Optional

from ..config import VLMGraspConfig
from .base import ImageInput, VLMBackend, draw_som_candidates, encode_image_to_jpeg_bytes
from .gemini import GeminiBackend
from .mock import MockVLMBackend
from .openai_compat import OpenAICompatBackend


def create_vlm_backend(
    config: VLMGraspConfig,
    *,
    backend_name: Optional[str] = None,
) -> VLMBackend:
    """Instantiate the selected VLM backend from `VLMGraspConfig`."""
    ep = config.get_backend_config(backend_name)
    common = dict(
        timeout_s=config.timeout_s,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_image_side=config.max_image_side,
        jpeg_quality=config.jpeg_quality,
        draw_som_boxes=config.draw_som_boxes,
    )
    provider = ep.provider.strip().lower()
    if provider == "openai_compat":
        return OpenAICompatBackend(ep, **common)
    if provider == "gemini":
        return GeminiBackend(ep, **common)
    if provider == "mock":
        return MockVLMBackend(ep, **common)
    raise ValueError(f"Unsupported VLM provider {ep.provider!r} for backend {ep.name!r}")


__all__ = [
    "ImageInput",
    "VLMBackend",
    "OpenAICompatBackend",
    "GeminiBackend",
    "MockVLMBackend",
    "create_vlm_backend",
    "draw_som_candidates",
    "encode_image_to_jpeg_bytes",
]
