#!/usr/bin/env bash
# Build llama.cpp with CUDA at the same release the Mac study used (build 12977, commit 1579b0254).
# Usage: bash scripts/build_llama_cpp.sh [install_dir]   (default ~/llama.cpp)
set -euo pipefail
DIR="${1:-$HOME/llama.cpp}"
TAG="b12977"
EXPECT="1579b0254"
if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$DIR"
fi
cd "$DIR"
git fetch --tags --quiet
git checkout --quiet "$TAG"
HEAD=$(git rev-parse --short=9 HEAD)
if [ "$HEAD" != "$EXPECT" ]; then
  echo "WARNING: tag $TAG is commit $HEAD, expected $EXPECT. Continuing; note it in results/ENVIRONMENT.md." >&2
fi
# RTX 4090 = compute capability 8.9
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target llama-server
echo
echo "built: $DIR/build/bin/llama-server"
echo "add to PATH:  export PATH=\"$DIR/build/bin:\$PATH\"   (or export LLAMA_SERVER=$DIR/build/bin/llama-server)"
"$DIR/build/bin/llama-server" --version || true
