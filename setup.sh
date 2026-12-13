#!/usr/bin/env bash
# Rebuild the environment: third-party Laya sources/weights + laya-mlx runtime + Python venv.
set -euo pipefail
cd "$(dirname "$0")"
[ -d laya-mlx ] || git clone --depth 1 https://github.com/mizorewww/laya-mlx.git
B=https://huggingface.co/convaiinnovations/laya/resolve/main
for f in README.md rl_agent_api.py rl_common.py email_utils.py rl_agent_config.json encoder/config.json \
         tokenizer/tokenizer.json tokenizer/tokenizer_config.json eval/results.json eval/results.md \
         typed-decisions/rl_agent_config.json typed-decisions/encoder/config.json \
         typed-decisions/tokenizer/tokenizer.json typed-decisions/tokenizer/tokenizer_config.json typed-decisions/model.safetensors \
         multilingual/rl_agent_config.json multilingual/encoder/config.json \
         multilingual/tokenizer/tokenizer.json multilingual/tokenizer/tokenizer_config.json multilingual/model.safetensors; do
  [ -f "laya/$f" ] || { mkdir -p "laya/$(dirname "$f")"; curl -sfL "$B/$f" -o "laya/$f"; }
done
[ -d .venv ] || uv venv -p 3.12 .venv
uv pip install -q -p .venv/bin/python torch "transformers>=4.48" safetensors numpy pandas datasets scikit-learn requests gradio kaggle pytest -e ./laya-mlx
mkdir -p data datasets review
echo "setup ok"
