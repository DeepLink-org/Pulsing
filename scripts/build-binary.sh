#!/usr/bin/env bash
# Path B: ``pulsing`` single binary (RustPython VM — pure Rust, no libpython).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=scripts/lib/platform.sh
source "$ROOT/scripts/lib/platform.sh"

RELEASE=0
OUT="dist/bin"
PACKAGE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --release) RELEASE=1; shift ;;
    --out)
      OUT="${2:?--out requires a directory}"
      shift 2
      ;;
    --package) PACKAGE=1; shift ;;
    -h | --help)
      cat <<'EOF'
Usage: scripts/build-binary.sh [OPTIONS]

Build the pulsing single-binary CLI (pulsing-cli / RustPython).

Options:
  --release   Release build (default: debug)
  --out DIR   Directory for the binary (default: dist/bin)
  --package   Also create dist/pulsing-<platform>.tar.gz (or .zip on Windows)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

TAG="$(platform_tag)"
mkdir -p "$OUT"

CARGO_ARGS=(--locked -p pulsing-cli)

if [[ "$RELEASE" -eq 1 ]]; then
  cargo build --release "${CARGO_ARGS[@]}"
  SRC="target/release/pulsing"
else
  cargo build "${CARGO_ARGS[@]}"
  SRC="target/debug/pulsing"
fi

# Cargo appends .exe on Windows; name the artifact explicitly so that native
# tools (python, strip) never depend on MSYS' implicit ".exe" path lookup.
if [[ -f "${SRC}.exe" ]]; then
  SRC="${SRC}.exe"
fi

DEST="$OUT/pulsing-${TAG}"
if [[ "$SRC" == *.exe ]]; then
  DEST="${DEST}.exe"
fi
cp "$SRC" "$DEST"
chmod +x "$DEST"

# Extra symbol strip on the CLI artifact (profile.release only strips debuginfo for PyO3 safety).
if [[ "$RELEASE" -eq 1 ]] && command -v strip >/dev/null 2>&1; then
  strip "$DEST" 2>/dev/null || true
fi

echo "==> Binary: $DEST ($(du -h "$DEST" | awk '{print $1}'))"

if [[ "$PACKAGE" -eq 1 ]]; then
  PKG_DIR="$ROOT/dist"
  mkdir -p "$PKG_DIR"
  case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN* | Windows*)
      ARCHIVE="$PKG_DIR/pulsing-${TAG}.zip"
      # Git Bash on the Windows runners has no `zip` executable; package the
      # archive with the Python standard library instead. All paths are
      # relative to $ROOT so MSYS argument translation cannot rewrite them.
      PYTHON_BIN="$(command -v python || command -v python3 || true)"
      if [[ -z "$PYTHON_BIN" ]]; then
        echo "error: python is required to create ${ARCHIVE}" >&2
        exit 1
      fi
      "$PYTHON_BIN" - "$OUT" "$PKG_DIR" "$TAG" "$(basename "$DEST")" <<'PY'
import os
import sys
import zipfile

out, pkg_dir, tag, entry = sys.argv[1:5]
with zipfile.ZipFile(os.path.join(pkg_dir, "pulsing-%s.zip" % tag), "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(os.path.join(out, entry), entry)
PY
      ;;
    *)
      ARCHIVE="$PKG_DIR/pulsing-${TAG}.tar.gz"
      tar -czf "$ARCHIVE" -C "$OUT" "pulsing-${TAG}"
      ;;
  esac
  echo "==> Archive: $ARCHIVE"
fi
