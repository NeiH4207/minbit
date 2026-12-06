#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/docs/wasm}"
mkdir -p "${OUT_DIR}"

if ! command -v em++ >/dev/null 2>&1; then
  echo "Error: em++ (Emscripten) not found in PATH." >&2
  echo "Install emsdk (https://emscripten.org) and activate it before running this script." >&2
  exit 1
fi

echo "Building MinBit v4 WebAssembly (wasm32 + SIMD128) -> ${OUT_DIR}/minbit.mjs"
em++ -std=c++20 -O3 -flto -msimd128 -fexceptions \
  -Wall -Wextra -Wpedantic -DNDEBUG -DMINBIT_WASM \
  -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/src" \
  "${ROOT_DIR}/web/wasm/minbit_wasm.cpp" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sENVIRONMENT=web,worker,node \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=33554432 \
  -sMAXIMUM_MEMORY=536870912 \
  -sSTACK_SIZE=2097152 \
  -sEXPORTED_RUNTIME_METHODS='["HEAPU8","UTF8ToString"]' \
  -o "${OUT_DIR}/minbit.mjs"

ls -lh "${OUT_DIR}/minbit.mjs" "${OUT_DIR}/minbit.wasm"
