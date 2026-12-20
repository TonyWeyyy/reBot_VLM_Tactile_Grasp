"""Unified configuration loading and 1-line backend switching for `rebot_vlm_tactile_grasp`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "vlm_grasp.yaml"


@dataclass
class BackendEndpointConfig:
    """Connection parameters for a single VLM backend profile."""

    name: str
    provider: str                          # "openai_compat" | "gemini" | "mock"
    model: str
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    default_api_key: Optional[str] = None
    api_key: Optional[str] = None
    enable_thinking: bool = False
    extra_headers: Dict[str, str] = field(default_factory=dict)

    def resolve_api_key(self) -> Optional[str]:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env)
            if env_val:
                return env_val
        return self.default_api_key


@dataclass
class PolicyConfig:
    """Safety clamps & test-lift rules for mapping VLM output to tactile `GraspConfig`."""

    min_force_multiplier: float = 0.70
    max_force_multiplier: float = 1.35
    auto_enable_test_lift: bool = True
    default_test_lift_distance_m: float = 0.02
    default_test_lift_duration_s: float = 0.8
    default_test_lift_observe_s: float = 0.35
    default_max_escalations: int = 3
    hard_max_target_force: float = 12500.0
    hard_max_peak_taxel: float = 1850.0
    hard_max_torque_nm: float = 6.0
    # Scheme 3: VLM GraspPrior + stepless AUTO mode + arm-torque gravity feedforward
    stepless_auto_mode: bool = False
    gravity_feedforward_enabled: bool = True
    gravity_feedforward_safety_factor: float = 1.4
    gravity_feedforward_min_weight_n: float = 0.25
    gravity_feedforward_max_weight_n: float = 25.0
    gravity_feedforward_samples: int = 8
    auto_grasp_overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryConfig:
    """Persistence settings for real-world tactile grasp experience memory."""

    enabled: bool = True
    path: str = "data/grasp_memory.json"
    max_prompt_examples: int = 4
    use_memory_bias: bool = True


@dataclass
class WebServerConfig:
    """Interactive Web Console server settings."""

    host: str = "127.0.0.1"
    port: int = 8088
    stream_fps: float = 15.0
    jpeg_quality: int = 82
    default_dry_run: bool = False
    require_confirmation: bool = True


@dataclass
class VLMGraspConfig:
    """Top-level configuration for Phase 3 VLM-guided tactile grasping."""

    active_backend: str = "local"
    timeout_s: float = 45.0
    temperature: float = 0.1
    max_tokens: int = 700
    max_image_side: int = 768
    jpeg_quality: int = 88
    draw_som_boxes: bool = True
    backends: Dict[str, BackendEndpointConfig] = field(default_factory=dict)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    web: WebServerConfig = field(default_factory=WebServerConfig)
    integration: Dict[str, str] = field(default_factory=dict)
    base_dir: Optional[Path] = None

    def get_backend_config(self, backend_name: Optional[str] = None) -> BackendEndpointConfig:
        key = str(backend_name or self.active_backend).strip().lower()
        if key not in self.backends:
            avail = ", ".join(sorted(self.backends.keys()))
            raise KeyError(f"Unknown VLM backend {key!r}. Available: {avail}")
        return self.backends[key]

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs).expanduser()
        if p.is_absolute():
            return p
        root = self.base_dir or Path(__file__).resolve().parents[2]
        return (root / p).resolve()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, base_dir: Optional[Path] = None) -> "VLMGraspConfig":
        vlm = raw.get("vlm") or {}
        backends_raw = vlm.get("backends") or {}
        backends: Dict[str, BackendEndpointConfig] = {}
        for name, bcfg in backends_raw.items():
            if not isinstance(bcfg, Mapping):
                continue
            backends[str(name).lower()] = BackendEndpointConfig(
                name=str(name).lower(),
                provider=str(bcfg.get("provider", "openai_compat")),
                model=str(bcfg.get("model", "")),
                base_url=bcfg.get("base_url"),
                api_key_env=bcfg.get("api_key_env"),
                default_api_key=bcfg.get("default_api_key"),
                api_key=bcfg.get("api_key"),
                enable_thinking=bool(bcfg.get("enable_thinking", False)),
                extra_headers=dict(bcfg.get("extra_headers") or {}),
            )

        pol_raw = raw.get("policy") or {}
        pol = PolicyConfig(
            min_force_multiplier=float(pol_raw.get("min_force_multiplier", 0.70)),
            max_force_multiplier=float(pol_raw.get("max_force_multiplier", 1.35)),
            auto_enable_test_lift=bool(pol_raw.get("auto_enable_test_lift", True)),
            default_test_lift_distance_m=float(pol_raw.get("default_test_lift_distance_m", 0.02)),
            default_test_lift_duration_s=float(pol_raw.get("default_test_lift_duration_s", 0.8)),
            default_test_lift_observe_s=float(pol_raw.get("default_test_lift_observe_s", 0.35)),
            default_max_escalations=int(pol_raw.get("default_max_escalations", 3)),
            hard_max_target_force=float(pol_raw.get("hard_max_target_force", 12500.0)),
            hard_max_peak_taxel=float(pol_raw.get("hard_max_peak_taxel", 1850.0)),
            hard_max_torque_nm=float(pol_raw.get("hard_max_torque_nm", 6.0)),
            stepless_auto_mode=bool(pol_raw.get("stepless_auto_mode", False)),
            gravity_feedforward_enabled=bool(pol_raw.get("gravity_feedforward_enabled", True)),
            gravity_feedforward_safety_factor=float(pol_raw.get("gravity_feedforward_safety_factor", 1.4)),
            gravity_feedforward_min_weight_n=float(pol_raw.get("gravity_feedforward_min_weight_n", 0.25)),
            gravity_feedforward_max_weight_n=float(pol_raw.get("gravity_feedforward_max_weight_n", 25.0)),
            gravity_feedforward_samples=int(pol_raw.get("gravity_feedforward_samples", 8)),
            auto_grasp_overrides=dict(pol_raw.get("auto_grasp_overrides") or {}),
        )

        mem_raw = raw.get("memory") or {}
        mem = MemoryConfig(
            enabled=bool(mem_raw.get("enabled", True)),
            path=str(mem_raw.get("path", "data/grasp_memory.json")),
            max_prompt_examples=int(mem_raw.get("max_prompt_examples", 4)),
            use_memory_bias=bool(mem_raw.get("use_memory_bias", True)),
        )

        web_raw = raw.get("web") or {}
        web = WebServerConfig(
            host=str(web_raw.get("host", "127.0.0.1")),
            port=int(web_raw.get("port", 8088)),
            stream_fps=float(web_raw.get("stream_fps", 15.0)),
            jpeg_quality=int(web_raw.get("jpeg_quality", 82)),
            default_dry_run=bool(web_raw.get("default_dry_run", False)),
            require_confirmation=bool(web_raw.get("require_confirmation", True)),
        )

        return cls(
            active_backend=str(vlm.get("active_backend", "local")).strip().lower(),
            timeout_s=float(vlm.get("timeout_s", 45.0)),
            temperature=float(vlm.get("temperature", 0.1)),
            max_tokens=int(vlm.get("max_tokens", 700)),
            max_image_side=int(vlm.get("max_image_side", 768)),
            jpeg_quality=int(vlm.get("jpeg_quality", 88)),
            draw_som_boxes=bool(vlm.get("draw_som_boxes", True)),
            backends=backends,
            policy=pol,
            memory=mem,
            web=web,
            integration={k: str(v) for k, v in (raw.get("integration") or {}).items()},
            base_dir=base_dir,
        )

    @classmethod
    def from_yaml(
        cls,
        path: Optional[Union[str, Path]] = None,
        *,
        backend_override: Optional[str] = None,
        model_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
    ) -> "VLMGraspConfig":
        cfg_path = Path(path).expanduser().resolve() if path is not None else default_config_path()
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # base_dir is project root (parent of configs/)
        base_dir = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
        cfg = cls.from_dict(raw, base_dir=base_dir)
        if backend_override:
            cfg.active_backend = str(backend_override).strip().lower()
        active_ep = cfg.get_backend_config()
        if model_override:
            active_ep.model = str(model_override).strip()
        if base_url_override:
            active_ep.base_url = str(base_url_override).strip()
        return cfg
