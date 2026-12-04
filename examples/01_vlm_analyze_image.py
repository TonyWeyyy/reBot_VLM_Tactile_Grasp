#!/usr/bin/env python3
"""Example 01: Analyze a single RGB image with any configured VLM backend (`local` / `dashscope` / `gemini` / `mock`).

Usage:
    python3 examples/01_vlm_analyze_image.py --backend mock --instruction "轻轻拿走那个浅蓝色纸杯"
    python3 examples/01_vlm_analyze_image.py --backend local --image /path/to/table.jpg --instruction "抓起桌上的水瓶"
    python3 examples/01_vlm_analyze_image.py --backend dashscope --image /path/to/table.jpg --instruction "pick up the cup"
    python3 examples/01_vlm_analyze_image.py --backend gemini --image /path/to/table.jpg --instruction "pick up the cup"
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from rebot_vlm_tactile_grasp import CandidateObject, VLMGraspConfig, VLMTactileGraspPipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Single-image VLM physical reasoning + tactile policy synthesis")
    p.add_argument("--image", default=None, help="Path to RGB image (omit to use a synthetic blank frame)")
    p.add_argument("--instruction", default="轻轻拿走那个浅蓝色纸杯")
    p.add_argument("--backend", choices=("local", "dashscope", "gemini", "mock"), default="mock")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    args = p.parse_args()

    cfg = VLMGraspConfig.from_yaml(
        backend_override=args.backend,
        model_override=args.model,
        base_url_override=args.base_url,
    )
    pipe = VLMTactileGraspPipeline(cfg)

    image = args.image if args.image else np.full((480, 640, 3), 235, dtype=np.uint8)
    candidates = [
        CandidateObject(0, "light blue paper cup", 0.94, (110, 140, 220, 320), width_cm=7.2, height_cm=9.5),
        CandidateObject(1, "water bottle", 0.92, (360, 70, 470, 360), width_cm=6.8, height_cm=21.5),
    ]
    res = pipe.plan_grasp(image, args.instruction, candidates=candidates)

    print(
        json.dumps(
            {
                "backend": res.assessment.raw_backend,
                "model": res.assessment.raw_model,
                "latency_s": round(res.assessment.latency_s, 3),
                "assessment": res.assessment.to_dict(),
                "tactile_config": {
                    "preset": res.grasp_config.preset_name,
                    "target_force": res.grasp_config.target_force,
                    "max_peak_taxel": res.grasp_config.max_peak_taxel,
                    "max_hold_force": res.grasp_config.max_hold_force,
                    "kp_scale": res.grasp_config.kp_scale,
                    "test_lift_enabled": res.test_lift_config.enabled,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
