#!/usr/bin/env bash
# Fast, reproducible Lium GPU pod bootstrap (<3 min setup on a fresh Ubuntu/CUDA pod).
# Usage:
#   export HF_TOKEN="hf_..."
#   bash scripts/lium_setup.sh
set -euo pipefail

echo "=== [1/5] Checking GPU & Disk Budget ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h .

echo "=== [2/5] Installing uv (if missing) & system audio libs ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" -eq 0 ]; then
  apt-get update -qq && apt-get install -y -qq libsndfile1 ffmpeg git-lfs >/dev/null
fi

echo "=== [3/5] Syncing Python 3.11 environment ==="
uv sync --extra dev --extra tracking

echo "=== [4/5] Verifying Hugging Face auth & CUDA PyTorch ==="
if [ -n "${HF_TOKEN:-}" ]; then
  uv run huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
else
  echo "WARNING: HF_TOKEN not set. Set HF_TOKEN before accessing gated datasets or pushing checkpoints."
fi

uv run python -c "
import torch, transformers, onnxruntime
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
print('Transformers:', transformers.__version__, '| ORT:', onnxruntime.__version__)
"

echo "=== [5/5] Running unit tests (zero-leakage & click-metric guardrails) ==="
uv run pytest -q

echo "=== Lium pod ready! Remember to auto-push best checkpoints to HF Hub. ==="
