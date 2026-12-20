#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${VISITOR_PREFIX:-$HOME/.local/share/visitor}"
BIN_DIR="${VISITOR_BIN_DIR:-$HOME/.local/bin}"
LLAMA_COMMIT="5079a972341cd8a0efc6af42e3ee5ea604d1c8a7"
LLAMA_ARCHIVE_SHA256="ca4490cb82efd514bf106d75775e64f5beacaf4a361be678e5b2a09ded82988c"
PIP_VERSION="26.3.1"
PIP_WHEEL_SHA256="5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb"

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
trap 'rm -rf "$WORKDIR"' EXIT

log() { printf '[visitor] %s\n' "$*"; }
fail() { printf '[visitor] error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || missing+=("$1"); }

create_python_env() {
  local target="$1"
  if python3 -m venv "$target" 2>"$WORKDIR/venv-error.log"; then
    return 0
  fi
  rm -rf "$target"
  python3 -m venv --without-pip "$target" 2>>"$WORKDIR/venv-error.log" || {
    cat "$WORKDIR/venv-error.log" >&2
    fail "python3 venv support is unavailable; install python3-venv or use Python 3.10+ with venv support"
  }
  log "bootstrapping hash-verified pip because python3 venv lacks ensurepip"
  local wheel="pip-$PIP_VERSION-py3-none-any.whl"
  curl -L --fail --retry 3 -o "$WORKDIR/$wheel" "https://pypi.org/packages/py3/p/pip/$wheel"
  printf '%s  %s\n' "$PIP_WHEEL_SHA256" "$WORKDIR/$wheel" | sha256sum -c - >/dev/null
  PYTHONPATH="$WORKDIR/$wheel" "$target/bin/python" -m pip install --no-index --no-cache-dir "$WORKDIR/$wheel" >/dev/null
}

cleanup() {
  rm -rf "$WORKDIR"
}
trap cleanup EXIT

missing=()
for cmd in python3 curl tar g++ make readelf sha256sum; do need "$cmd"; done
if ((${#missing[@]})); then
  printf '[visitor] missing build requirements: %s\n' "${missing[*]}" >&2
  printf '[visitor] install them with your system package manager, then rerun install.sh.\n' >&2
  exit 1
fi

log "installing into $PREFIX"
mkdir -p "$PREFIX" "$BIN_DIR"

for item in apps core runtime docs requirements.txt README.md LICENSE; do
  rm -rf "$PREFIX/$item"
  cp -a "$ROOT/$item" "$PREFIX/$item"
done
rm -f "$PREFIX/runtime/libllama-vstrx.so"

node_ready=false
if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
  if node -e 'process.exit(Number(process.versions.node.split(".")[0]) >= 20 ? 0 : 1)' >/dev/null 2>&1; then
    node_ready=true
  fi
fi
if [[ "$node_ready" != true ]]; then
  case "$(uname -m)" in
    x86_64|amd64)
      node_arch="x64"
      node_sha="666148b9fe0c7e1301cc1b029e33a45e9e4a893f68d2d2bb1cc88a931a88a004"
      ;;
    aarch64|arm64)
      node_arch="arm64"
      node_sha="911d9c07af38c82be22cd0a3db613aabc578ba940b35380aeedadd6d48070bc1"
      ;;
    *)
      fail "node.js 20+ is required and no automatic download is available for architecture $(uname -m)"
      ;;
  esac
  node_version="v22.13.1"
  node_archive="node-$node_version-linux-$node_arch.tar.gz"
  log "installing Node.js $node_version runtime dependency"
  curl -L --fail --retry 3 -o "$WORKDIR/$node_archive" "https://nodejs.org/dist/$node_version/$node_archive"
  printf '%s  %s\n' "$node_sha" "$WORKDIR/$node_archive" | sha256sum -c - >/dev/null
  mkdir -p "$PREFIX/runtime/node"
  tar -xzf "$WORKDIR/$node_archive" -C "$PREFIX/runtime/node" --strip-components=1
fi
if [[ -x "$PREFIX/runtime/node/bin/node" ]]; then
  export PATH="$PREFIX/runtime/node/bin:$PATH"
fi
command -v node >/dev/null 2>&1 || fail "node.js 20+ is required"
command -v npm >/dev/null 2>&1 || fail "npm is required"
NODE_BIN="$(command -v node)"

log "creating Python environment"
create_python_env "$PREFIX/.venv"
"$PREFIX/.venv/bin/pip" install --upgrade pip >/dev/null
"$PREFIX/.venv/bin/pip" install -r "$PREFIX/requirements.txt"

log "installing TUI dependencies"
(
  cd "$PREFIX/apps/tui"
  npm ci
  npm run typecheck
  npm run build
  rm -rf node_modules
)

if [[ "$node_ready" != true && -x "$PREFIX/runtime/node/bin/node" ]]; then
  mv "$PREFIX/runtime/node/bin/node" "$PREFIX/runtime/node-runtime.tmp"
  rm -rf "$PREFIX/runtime/node"
  mkdir -p "$PREFIX/runtime/node/bin"
  mv "$PREFIX/runtime/node-runtime.tmp" "$PREFIX/runtime/node/bin/node"
fi

CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" ]]; then
  log "installing temporary cmake build dependency"
  create_python_env "$WORKDIR/build-venv"
  "$WORKDIR/build-venv/bin/pip" install --upgrade pip >/dev/null
  "$WORKDIR/build-venv/bin/pip" install 'cmake>=3.26' >/dev/null
  CMAKE_BIN="$WORKDIR/build-venv/bin/cmake"
fi

log "downloading llama.cpp $LLAMA_COMMIT"
curl -L --fail --retry 3 -o "$WORKDIR/llama.cpp.tar.gz" \
  "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_COMMIT.tar.gz"
printf '%s  %s\n' "$LLAMA_ARCHIVE_SHA256" "$WORKDIR/llama.cpp.tar.gz" | sha256sum -c - >/dev/null
mkdir -p "$WORKDIR/llama.cpp"
tar -xzf "$WORKDIR/llama.cpp.tar.gz" -C "$WORKDIR/llama.cpp" --strip-components=1
python3 - "$WORKDIR/llama.cpp" <<'PYEOF'
import sys
from pathlib import Path
root = Path(sys.argv[1])
path = root / "cmake" / "build-info.cmake"
text = path.read_text()
text = text.replace(
    "OUTPUT_STRIP_TRAILING_WHITESPACE\n        RESULT_VARIABLE",
    "OUTPUT_STRIP_TRAILING_WHITESPACE\n        ERROR_QUIET\n        RESULT_VARIABLE",
)
path.write_text(text)
for relative, old, new in [
    ("common/CMakeLists.txt", 'message(WARNING "Git repository not found;', 'message(STATUS "Git repository not found;'),
    ("scripts/ui-assets.cmake", 'message(WARNING "UI: no assets available', 'message(STATUS "UI: no assets available'),
]:
    path = root / relative
    text = path.read_text().replace(old, new)
    path.write_text(text)
PYEOF

build_jobs() {
  if [[ -n "${VISITOR_BUILD_JOBS:-}" ]]; then
    [[ "$VISITOR_BUILD_JOBS" =~ ^[0-9]+$ ]] && (( VISITOR_BUILD_JOBS > 0 )) || fail "VISITOR_BUILD_JOBS must be a positive integer"
    printf '%s\n' "$VISITOR_BUILD_JOBS"
    return
  fi
  local cpus=1 mem_jobs=0 jobs=1 mem_kb=0
  if command -v nproc >/dev/null 2>&1; then cpus="$(nproc)"; fi
  if [[ -r /proc/meminfo ]]; then
    mem_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    if [[ "$mem_kb" =~ ^[0-9]+$ ]]; then mem_jobs=$((mem_kb / 1500000)); fi
  fi
  jobs="$cpus"
  if (( mem_jobs > 0 && mem_jobs < jobs )); then jobs="$mem_jobs"; fi
  if (( jobs < 1 )); then jobs=1; fi
  printf '%s\n' "$jobs"
}

JOBS="$(build_jobs)"
log "building stock llama.cpp runtime with $JOBS parallel jobs"
"$CMAKE_BIN" -S "$WORKDIR/llama.cpp" -B "$WORKDIR/llama-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_CCACHE=OFF
"$CMAKE_BIN" --build "$WORKDIR/llama-build" --parallel "$JOBS" --target llama-cli llama-server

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
# install the payload as the libllama the binaries actually load; the real
# library stays reachable under its patched soname for the payload to forward to.
cp "$real_lib" "$PREFIX/runtime/llama-bin/libllama-original.so"
cp "$PREFIX/runtime/libllama-vstrx.so" "$real_lib"
strings "$real_lib" | grep vstrx >/dev/null 2>&1 || fail "Visitor payload was not installed as libllama"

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
export PATH="$PREFIX/runtime/node/bin:\$PATH"
cd "$PREFIX/apps/tui"
exec "$NODE_BIN" "$PREFIX/apps/tui/dist/vh-cli.js" "\$@"
EOF2
chmod +x "$BIN_DIR/vh-cli"

cat > "$PREFIX/INSTALL_INFO.txt" <<EOF2
Visitor installed at: $PREFIX
Command: vh-cli
Bundled llama-cli: $PREFIX/bin/vh-llama-cli
Runtime directory: $PREFIX/runtime/llama-bin
Runtime payload: $PREFIX/runtime/libllama-vstrx.so
llama.cpp commit: $LLAMA_COMMIT

Temporary build source, Node.js build tooling, TypeScript dependencies, and intermediates were removed. Python dependencies and the bundled runtime remain inside the installation prefix because vh-cli uses them.
EOF2

log "installed: vh-cli"
log "bundled llama-cli: $PREFIX/bin/vh-llama-cli"
log "temporary build dependencies removed"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) log "note: add $BIN_DIR to PATH or run $BIN_DIR/vh-cli" ;;
esac
