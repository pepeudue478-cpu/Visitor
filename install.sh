#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${VISITOR_PREFIX:-$HOME/.local/share/visitor}"
BIN_DIR="${VISITOR_BIN_DIR:-$HOME/.local/bin}"
LLAMA_COMMIT="5079a972341cd8a0efc6af42e3ee5ea604d1c8a7"

while (($#)); do
  case "$1" in
    --prefix)
      [[ $# -ge 2 ]] || { printf '[visitor] error: --prefix requires a value\n' >&2; exit 1; }
      PREFIX="$2"
      shift 2
      ;;
    --bin-dir)
      [[ $# -ge 2 ]] || { printf '[visitor] error: --bin-dir requires a value\n' >&2; exit 1; }
      BIN_DIR="$2"
      shift 2
      ;;
    --help|-h)
      printf 'usage: %s [--prefix PATH] [--bin-dir PATH]\n' "$0"
      exit 0
      ;;
    *)
      printf '[visitor] error: unknown option: %s\n' "$1" >&2
      exit 1
      ;;
  esac
done

WORKDIR="$(mktemp -d /tmp/visitor-build.XXXXXX)"

log() { printf '[visitor] %s\n' "$*"; }
fail() { printf '[visitor] error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || missing+=("$1"); }

cleanup() {
  rm -rf "$WORKDIR"
}
trap cleanup EXIT

missing=()
for cmd in python3 node npm curl tar g++ make readelf; do need "$cmd"; done
if ((${#missing[@]})); then
  printf '[visitor] missing build requirements: %s\n' "${missing[*]}" >&2
  printf '[visitor] install them with your system package manager, then rerun install.sh.\n' >&2
  exit 1
fi

log "installing into $PREFIX"
mkdir -p "$PREFIX" "$BIN_DIR"

for item in apps core runtime patches lab validation docs assets requirements.txt README.md LICENSE; do
  rm -rf "$PREFIX/$item"
  cp -a "$ROOT/$item" "$PREFIX/$item"
done
rm -f "$PREFIX/runtime/libllama-vstrx.so"

log "creating Python environment"
python3 -m venv "$PREFIX/.venv"
"$PREFIX/.venv/bin/pip" install --upgrade pip >/dev/null
"$PREFIX/.venv/bin/pip" install -r "$PREFIX/requirements.txt"

log "installing TUI dependencies"
(
  cd "$PREFIX/apps/tui"
  npm ci
)

CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" ]]; then
  log "installing temporary cmake build dependency"
  python3 -m venv "$WORKDIR/build-venv"
  "$WORKDIR/build-venv/bin/pip" install --upgrade pip >/dev/null
  "$WORKDIR/build-venv/bin/pip" install 'cmake>=3.26' >/dev/null
  CMAKE_BIN="$WORKDIR/build-venv/bin/cmake"
fi

log "downloading llama.cpp $LLAMA_COMMIT"
curl -L --fail --retry 3 -o "$WORKDIR/llama.cpp.tar.gz" \
  "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_COMMIT.tar.gz"
mkdir -p "$WORKDIR/llama.cpp"
tar -xzf "$WORKDIR/llama.cpp.tar.gz" -C "$WORKDIR/llama.cpp" --strip-components=1

log "building stock llama.cpp runtime"
"$CMAKE_BIN" -S "$WORKDIR/llama.cpp" -B "$WORKDIR/llama-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF
"$CMAKE_BIN" --build "$WORKDIR/llama-build" --parallel "$(nproc)" --target llama-cli llama-server

mkdir -p "$PREFIX/runtime/llama-bin"
cp -a "$WORKDIR/llama-build/bin/." "$PREFIX/runtime/llama-bin/"

python3 - "$WORKDIR" "$PREFIX" <<'PYEOF'
import sys
from pathlib import Path
workdir, prefix = map(Path, sys.argv[1:3])
bin_dir = prefix / "runtime" / "llama-bin"
needle = str(workdir / "llama-build" / "bin").encode() + b":"
replacement = b"$ORIGIN\0"
for file in bin_dir.iterdir():
    if not file.is_file() or file.is_symlink():
        continue
    data = bytearray(file.read_bytes())
    if needle not in data:
        continue
    pos = data.find(needle)
    data[pos:pos + len(needle)] = replacement + b"\0" * (len(needle) - len(replacement))
    file.write_bytes(data)
PYEOF

real_lib="$(find "$PREFIX/runtime/llama-bin" -maxdepth 1 -type f -name 'libllama.so.1.*' | sort | tail -1)"
[[ -n "$real_lib" ]] || fail "dynamic libllama.so.1 was not produced by the llama.cpp build"
cp "$real_lib" "$PREFIX/runtime/llama-bin/libllamz.so.1.2.0"
ln -sfn libllamz.so.1.2.0 "$PREFIX/runtime/llama-bin/libllamz.so.1"
"$PREFIX/.venv/bin/python" - "$PREFIX" <<'PYEOF'
import sys
from pathlib import Path
prefix = Path(sys.argv[1])
sys.path.insert(0, str(prefix / "core"))
import visitor_graft
visitor_graft.patch_real_soname(prefix / "runtime" / "llama-bin" / "libllamz.so.1.2.0", "libllama.so.1", "libllamz.so.1")
PYEOF
readelf -d "$PREFIX/runtime/llama-bin/libllamz.so.1.2.0" | grep -q 'Library soname: \[libllamz.so.1\]' || fail "failed to patch the real libllama SONAME"

log "building Visitor runtime payload"
"$PREFIX/runtime/build.sh" "$WORKDIR/llama.cpp" "$PREFIX/runtime/llama-bin" "$PREFIX/runtime/libllama-vstrx.so"
readelf -d "$PREFIX/runtime/libllama-vstrx.so" | grep -q 'Shared library: \[libllamz.so.1\]' || fail "Visitor payload did not link against the patched real libllama"
rm -f "$PREFIX/runtime/llama-bin/libllamz.so.1" "$PREFIX/runtime/llama-bin/libllamz.so.1.2.0"

mkdir -p "$PREFIX/bin"
cat > "$PREFIX/bin/vh-llama-cli" <<EOF2
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$PREFIX/runtime/llama-bin:\${LD_LIBRARY_PATH:-}"
exec "$PREFIX/runtime/llama-bin/llama-cli" "\$@"
EOF2
chmod +x "$PREFIX/bin/vh-llama-cli"

cat > "$BIN_DIR/vh-cli" <<EOF2
#!/usr/bin/env bash
export VISITOR_HOME="$PREFIX"
cd "$PREFIX/apps/tui"
exec "$PREFIX/apps/tui/node_modules/.bin/tsx" "$PREFIX/apps/tui/src/App.tsx" "\$@"
EOF2
chmod +x "$BIN_DIR/vh-cli"

cat > "$PREFIX/INSTALL_INFO.txt" <<EOF2
Visitor installed at: $PREFIX
Command: vh-cli
Bundled llama-cli: $PREFIX/bin/vh-llama-cli
Runtime directory: $PREFIX/runtime/llama-bin
Runtime payload: $PREFIX/runtime/libllama-vstrx.so
llama.cpp commit: $LLAMA_COMMIT

Temporary build source and intermediates were removed. Python and Node runtime dependencies remain inside the installation prefix because vh-cli uses them.
EOF2

log "installed: vh-cli"
log "bundled llama-cli: $PREFIX/bin/vh-llama-cli"
log "temporary build dependencies removed"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) log "note: add $BIN_DIR to PATH or run $BIN_DIR/vh-cli" ;;
esac
