#!/usr/bin/env bash
# Launch local Qwen3-VL-32B (4-bit quantized) on RTX 4090 D 48GB alongside YOLOE + AnyGrasp.
#
# Usage:
#   # Mode 1: vLLM (recommended, OpenAI-compatible on http://127.0.0.1:8000/v1)
#   bash scripts/start_local_qwen3_vl_32b.sh vllm
#
#   # Mode 2: Ollama (zero-setup GGUF/Q4, OpenAI-compatible on http://127.0.0.1:11434/v1)
#   bash scripts/start_local_qwen3_vl_32b.sh ollama
#
# Environment overrides:
#   VLM_MODEL="Qwen/Qwen3-VL-32B-Instruct-AWQ"   # or local HuggingFace / ModelScope snapshot path
#   VLM_PORT=8000
#   GPU_MEM_UTIL=0.62    # 0.62 * 48GB ≈ 29.8GB -> leaves ~18GB free VRAM for YOLOE + AnyGrasp!
#   MAX_MODEL_LEN=4096

set -euo pipefail

# Fix Ubuntu GNOME / Clash mixed-port `socks://127.0.0.1:7897/` which httpx2/huggingface_hub rejects
for var in ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy; do
  val="${!var:-}"
  if [[ "${val}" == socks://* ]]; then
    export "${var}=http://${val#socks://}"
  fi
done
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${no_proxy:-127.0.0.1,localhost}"

# Avoid FlashInfer JIT failing on older host /usr/local/cuda-12.1 nvcc (and use bundled cu13 nvcc if present)
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
CU13_DIR="$(python3 -c 'import pathlib, site; dirs=[pathlib.Path(p)/"nvidia"/"cu13" for p in site.getsitepackages()]; print(next((str(d) for d in dirs if (d/"bin"/"nvcc").is_file()), ""))' 2>/dev/null || true)"
if [[ -n "${CU13_DIR}" ]]; then
  export CUDA_HOME="${CU13_DIR}"
  export PATH="${CU13_DIR}/bin:${PATH}"
fi

MODE="${1:-vllm}"
PORT="${VLM_PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.62}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

if [[ "$MODE" == "vllm" ]]; then
  # Official 4-bit AWQ community standard (19.1 GB, 270k+ downloads);
  # Alternative official FP8 (~33 GB): VLM_MODEL="Qwen/Qwen3-VL-32B-Instruct-FP8" GPU_MEM_UTIL=0.80
  MODEL="${VLM_MODEL:-QuantTrio/Qwen3-VL-32B-Instruct-AWQ}"
  if ! command -v vllm >/dev/null 2>&1; then
    echo "[Error] 'vllm' not found in current environment."
    echo "Suggested setup in a dedicated conda env (keeps your rebot/yolo env untouched):"
    echo "  conda create -n vllm-vlm python=3.11 -y && conda activate vllm-vlm"
    echo "  pip install -U vllm>=0.11.0 qwen-vl-utils"
    echo "  # China mirror optional: export HF_ENDPOINT=https://hf-mirror.com"
    exit 1
  fi
  echo "Starting vLLM OpenAI-compatible server for ${MODEL} on port ${PORT} (gpu_mem_util=${GPU_MEM_UTIL})..."
  exec vllm serve "${MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype auto \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --limit-mm-per-prompt '{"image": 2}' \
    --trust-remote-code

elif [[ "$MODE" == "ollama" ]]; then
  MODEL="${VLM_MODEL:-qwen3-vl:32b}"
  if ! command -v ollama >/dev/null 2>&1; then
    echo "[Error] 'ollama' not found. Install from https://ollama.com/download/linux:"
    echo "  curl -fsSL https://ollama.com/install.sh | sh"
    echo "Then pull & run: ollama pull ${MODEL}"
    exit 1
  fi
  echo "Pulling (if needed) and serving ${MODEL} via Ollama on http://127.0.0.1:11434/v1 ..."
  ollama pull "${MODEL}"
  echo "Remember to set in configs/vlm_grasp.yaml (or pass --base-url http://127.0.0.1:11434/v1 --model ${MODEL}):"
  echo "  local.base_url: http://127.0.0.1:11434/v1"
  echo "  local.model: ${MODEL}"
  exec ollama serve
else
  echo "Usage: $0 [vllm|ollama]"
  exit 1
fi
