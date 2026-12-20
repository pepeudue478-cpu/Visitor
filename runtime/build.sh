#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_SRC="${1:-$ROOT/llama.cpp}"
REAL_LIB_DIR="${2:-$ROOT/llama-stock-build/bin}"
OUT="${3:-$ROOT/runtime/libllama-vstrx.so}"

SHA256_OBJ="${TMPDIR:-/tmp}/vstrx-sha256-$$.o"
trap 'rm -f "$SHA256_OBJ"' EXIT
cc -O2 -fPIC -I"$LLAMA_SRC/vendor/hash" \
  -c "$LLAMA_SRC/vendor/hash/sha256/sha256.c" -o "$SHA256_OBJ"

STATIC_FLAGS=""
if echo 'int main(){return 0;}' | g++ -x c++ - -static-libstdc++ -static-libgcc -o /dev/null 2>/dev/null; then
  STATIC_FLAGS="-static-libstdc++ -static-libgcc"
else
  echo "[visitor] static libstdc++ unavailable; linking dynamically (payload still runs on this machine)" >&2
fi

g++ -std=c++17 -shared -fPIC -O2 \
  -I"$ROOT/runtime" \
  -I"$LLAMA_SRC/tools/cli" \
  -I"$LLAMA_SRC/common" \
  -I"$LLAMA_SRC/vendor" \
  -I"$LLAMA_SRC/vendor/nlohmann" \
  -I"$LLAMA_SRC/vendor/hash" \
  -I"$LLAMA_SRC/ggml/include" \
  -I"$LLAMA_SRC/include" \
  "$ROOT/runtime/vstrx.cpp" \
  "$ROOT/runtime/vshim.cpp" \
  "$LLAMA_SRC/vendor/hash/hash.cpp" \
  "$SHA256_OBJ" \
  -L"$REAL_LIB_DIR" \
  -Wl,--no-as-needed -Wl,-l:libllamz.so.1 -Wl,--as-needed \
  -Wl,-Bsymbolic-functions -Wl,-soname,libllama.so.1 -Wl,--exclude-libs,ALL -Wl,-rpath,'$ORIGIN' \
  -o "$OUT" -ldl $STATIC_FLAGS

echo "$OUT"
