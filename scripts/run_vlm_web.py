#!/usr/bin/env python3
"""Launch the standalone interactive Web Console for multi-turn VLM + RGB-D + Tactile control.

Examples:
    # Real robot + local Qwen3-VL-32B (vLLM)
    conda activate rebotarm
    python3 scripts/run_vlm_web.py --backend local --port 8088

    # Zero-hardware interactive simulation (test UI & multi-turn chat immediately)
    python3 scripts/run_vlm_web.py --mock --backend mock --port 8088

    # Real robot in Dry-Run safety mode (live RGB/Depth/Tactile/Pose + VLM planning, no arm motion)
    python3 scripts/run_vlm_web.py --backend local --dry-run
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rebot_vlm_tactile_grasp.cli import main_web  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main_web())
