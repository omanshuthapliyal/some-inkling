#!/usr/bin/env bash
# Download the GGUF model files used by the experiments (about 17 GB each).
#   bash scripts/download_models.sh            # varloop + qwen38 + gemma4 (all that the core runs need)
#   bash scripts/download_models.sh varloop    # just one
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS_DIR="${SIE_MODELS_DIR:-models}"
declare -A REPO=( [varloop]="ggml-org/TML-d24-varloop-research-GGUF" [inkling2mini]="ggml-org/Inkling-2-Mini-GGUF"
                  [qwen38]="unsloth/Qwen3.8-27B-GGUF" [gemma4]="google/gemma-4-31B-it-qat-q4_0-gguf" )
declare -A FILE=( [varloop]="TML-d24-varloop-research-IQ4_NL.gguf" [inkling2mini]="Inkling-2-Mini-IQ4_NL.gguf"
                  [qwen38]="Qwen3.8-27B-UD-Q4_K_M.gguf" [gemma4]="gemma-4-31B_q4_0-it.gguf" )
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(varloop qwen38 gemma4)
for n in "${NAMES[@]}"; do
  echo "== $n: ${REPO[$n]} / ${FILE[$n]}"
  uv run hf download "${REPO[$n]}" "${FILE[$n]}" --local-dir "$MODELS_DIR/$n"
done
ls -la "$MODELS_DIR"/*/*.gguf
