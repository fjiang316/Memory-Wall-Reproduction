#!/usr/bin/env bash
# One-time setup for E2-E5: build llama.cpp (CPU only) and fetch the GGUF models.
#
#   bash scripts/setup_llama.sh            # build + download + quantize (~20-40 min, ~20 GB disk)
#   bash scripts/setup_llama.sh --small    # only Qwen2.5-0.5B (smoke tests, ~5 GB)
#
# Models: Qwen2.5-Instruct 0.5B / 1.5B / 3B, official GGUF files from Hugging Face.
# Formats are made from the FP16 file with llama-quantize, so every format of a model
# has the same weights; only bytes per weight change (that is the variable we study):
#   F32 4 B/w | F16 2 B/w | Q8_0 34 B per 32 w (1.06) | Q4_0 18 B per 32 w (0.56) | Q4_K_M ~0.6
# The 3B model uses the official Q8_0/Q4_0 files (its FP16 is split in two files and is
# too large for WSL's default 8 GB of RAM anyway).
#
# Needs: git, cmake, a C++ compiler, curl.  On Ubuntu/WSL:  sudo apt install -y cmake curl
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/llm_common.sh

SMALL=0
[[ "${1:-}" == "--small" ]] && SMALL=1

# ---------------------------------------------------------------- build llama.cpp
if [[ ! -x "$LLAMA_BIN/llama-bench" ]]; then
  echo "== building llama.cpp $LLAMA_TAG (CPU only)"
  mkdir -p third_party
  if [[ ! -d third_party/llama.cpp ]]; then
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp third_party/llama.cpp
  fi
  EXTRA=()
  [[ "$(uname)" == "Darwin" ]] && EXTRA=(-DGGML_METAL=OFF)   # CPU only, same as the i7 runs
  cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CURL=OFF -DGGML_BLAS=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF "${EXTRA[@]}" > /dev/null
  cmake --build third_party/llama.cpp/build -j "$(ncpu)" \
        --target llama-bench llama-batched-bench llama-quantize > /dev/null
fi
"$LLAMA_BIN/llama-bench" --version 2>&1 | head -2 | tee results/llama_version.txt

# ---------------------------------------------------------------- download models
mkdir -p models
HF=https://huggingface.co/Qwen
fetch() {  # fetch <repo> <file> <dest>
  if [[ -s "$3" ]]; then echo "   have $3"; return; fi
  echo "   downloading $2"
  curl -L --fail --retry 3 -o "$3.part" "$HF/$1/resolve/main/$2" && mv "$3.part" "$3"
}
quant() {  # quant <src> <dst> <type>
  if [[ -s "$2" ]]; then echo "   have $2"; return; fi
  echo "   quantizing -> $2"
  "$LLAMA_BIN/llama-quantize" --allow-requantize "$1" "$2" "$3" > /dev/null 2>&1
}

echo "== Qwen2.5-0.5B"
fetch Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-fp16.gguf models/qwen2.5-0.5b-F16.gguf
for t in F32 Q8_0 Q4_0 Q4_K_M; do quant models/qwen2.5-0.5b-F16.gguf models/qwen2.5-0.5b-$t.gguf $t; done

if (( ! SMALL )); then
  echo "== Qwen2.5-1.5B"
  fetch Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-fp16.gguf models/qwen2.5-1.5b-F16.gguf
  for t in Q8_0 Q4_0 Q4_K_M; do quant models/qwen2.5-1.5b-F16.gguf models/qwen2.5-1.5b-$t.gguf $t; done
  # F32 1.5B is 6.2 GB: only if the machine has room (set BIG=1)
  if [[ "${BIG:-0}" == 1 ]]; then quant models/qwen2.5-1.5b-F16.gguf models/qwen2.5-1.5b-F32.gguf F32; fi

  echo "== Qwen2.5-3B"
  # 3B Q8_0 is 3.3 GB: skip it on machines with < 12 GB RAM (e.g. an 8 GB M1)
  MEM_GB=$(( $( (sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/ {print $2*1024}' /proc/meminfo) ) / 1073741824 ))
  if (( MEM_GB >= 12 )); then
    fetch Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q8_0.gguf models/qwen2.5-3b-Q8_0.gguf
  fi
  fetch Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_0.gguf models/qwen2.5-3b-Q4_0.gguf
fi

ls -lh models/*.gguf
echo "== setup done. Next: bash scripts/run_llm.sh"
