"""OpenAI-compatible multimodal backend for BOTH local Qwen3-VL-32B (vLLM/Ollama) and DashScope Qwen-VL.

Uses Python's standard `urllib.request` so it runs cleanly in any robotics conda environment
with zero extra HTTP client dependencies.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Sequence, Tuple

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
    extract_json_object,
)
from .base import ImageInput, VLMBackend, encode_image_to_jpeg_bytes, jpeg_bytes_to_b64


class OpenAICompatBackend(VLMBackend):
    """Multimodal Chat Completions client supporting local vLLM / Ollama / SGLang and Alibaba DashScope."""

    def _chat_url(self) -> str:
        base = (self.endpoint.base_url or "http://127.0.0.1:8000/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _models_url(self) -> str:
        base = (self.endpoint.base_url or "http://127.0.0.1:8000/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        return f"{base}/models"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key = self.endpoint.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(self.endpoint.extra_headers)
        return headers

    def _urlopen(self, req: urllib.request.Request, *, timeout: float):
        # Never route loopback local VLM servers (127.0.0.1 / localhost) through desktop proxies
        host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        with self._urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def _build_payload(
        self,
        image_b64: str,
        user_prompt: str,
        *,
        include_extras: bool = True,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.endpoint.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }
        if include_extras:
            payload["response_format"] = {"type": "json_object"}
            base_l = (self.endpoint.base_url or "").lower()
            if not self.endpoint.enable_thinking:
                if "dashscope" in base_l:
                    payload["enable_thinking"] = False
                elif "11434" not in base_l:
                    # vLLM / SGLang Qwen3 thinking toggle
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def analyze_scene(
        self,
        image: ImageInput,
        instruction: str,
        *,
        candidates: Optional[Sequence[CandidateObject]] = None,
        memory_entries: Optional[Sequence[GraspMemoryEntry]] = None,
        is_bgr: bool = True,
    ) -> PhysicalGraspAssessment:
        api_key = self.endpoint.resolve_api_key()
        if self.endpoint.name == "dashscope" and not api_key:
            raise RuntimeError(
                f"DashScope backend requires environment variable {self.endpoint.api_key_env or 'DASHSCOPE_API_KEY'}."
            )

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
        user_prompt = build_user_prompt(instruction, candidates=candidates, memory_entries=memory_entries)
        url = self._chat_url()

        try:
            resp_json = self._post_json(url, self._build_payload(image_b64, user_prompt, include_extras=True))
        except urllib.error.HTTPError as exc:
            # Some local servers reject optional chat_template_kwargs or response_format -> retry clean payload
            if exc.code in (400, 422):
                resp_json = self._post_json(
                    url, self._build_payload(image_b64, user_prompt, include_extras=False)
                )
            else:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"VLM HTTP {exc.code} from {url}: {detail}") from exc

        choices = resp_json.get("choices") or []
        if not choices:
            raise RuntimeError(f"VLM response missing choices: {resp_json}")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        parsed = extract_json_object(str(content))
        return PhysicalGraspAssessment.from_dict(
            parsed,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=time.monotonic() - t0,
        )

    def _build_chat_payload(
        self,
        image_b64: str,
        user_prompt: str,
        history: Optional[Sequence[ChatMessage]] = None,
        *,
        include_extras: bool = True,
    ) -> Dict[str, Any]:
        messages: list[Dict[str, Any]] = [{"role": "system", "content": CHAT_AGENT_SYSTEM_PROMPT}]
        for turn in list(history or [])[-12:]:
            if turn.role in ("user", "assistant") and turn.content:
                messages.append({"role": turn.role, "content": turn.content})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": user_prompt},
                ],
            }
        )
        payload: Dict[str, Any] = {
            "model": self.endpoint.model,
            "temperature": max(0.1, self.temperature),
            "max_tokens": max(700, self.max_tokens),
            "messages": messages,
        }
        if include_extras:
            payload["response_format"] = {"type": "json_object"}
            base_l = (self.endpoint.base_url or "").lower()
            if not self.endpoint.enable_thinking:
                if "dashscope" in base_l:
                    payload["enable_thinking"] = False
                elif "11434" not in base_l:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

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
        api_key = self.endpoint.resolve_api_key()
        if self.endpoint.name == "dashscope" and not api_key:
            raise RuntimeError(
                f"DashScope backend requires environment variable {self.endpoint.api_key_env or 'DASHSCOPE_API_KEY'}."
            )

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
        user_prompt = build_chat_turn_prompt(
            user_message,
            candidates=candidates,
            memory_entries=memory_entries,
            robot_status=robot_status,
        )
        url = self._chat_url()

        try:
            resp_json = self._post_json(
                url,
                self._build_chat_payload(image_b64, user_prompt, history=history, include_extras=True),
            )
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422):
                resp_json = self._post_json(
                    url,
                    self._build_chat_payload(image_b64, user_prompt, history=history, include_extras=False),
                )
            else:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"VLM HTTP {exc.code} from {url}: {detail}") from exc

        choices = resp_json.get("choices") or []
        if not choices:
            raise RuntimeError(f"VLM response missing choices: {resp_json}")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        parsed = extract_json_object(str(content))
        return ConversationalActionPlan.from_dict(
            parsed,
            raw_backend=self.name,
            raw_model=self.model,
            latency_s=time.monotonic() - t0,
        )

    def health_check(self) -> Tuple[bool, str]:
        api_key = self.endpoint.resolve_api_key()
        if self.endpoint.name == "dashscope" and not api_key:
            return False, f"Missing env var {self.endpoint.api_key_env or 'DASHSCOPE_API_KEY'}"
        url = self._models_url()
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with self._urlopen(req, timeout=min(8.0, self.timeout_s)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "") for m in (data.get("data") or []) if isinstance(m, dict)]
            preview = ", ".join(models[:4]) if models else "connected"
            return True, f"{self.name} OK ({url}) -> models=[{preview}]"
        except Exception as exc:
            return False, f"{self.name} unreachable at {url}: {exc}"
