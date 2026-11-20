#!/usr/bin/env bash
# One command from a fresh checkout to a verified TrenchTwin demo.
#
#   scripts/make_demo.sh [--skip-tests] [--out DIR] [--port N] [--serve]
#
# 1. Creates .venv (Python >= 3.10) and installs the package with dev extras if it is missing.
#    With uv on PATH it uses `uv venv` + `uv pip install`, otherwise `python -m venv` + pip.
#    This is the only step that can touch the network (package index), and only on first run.
# 2. Runs the quick test suite (pytest -q -m "not slow"). A failing suite stops the script;
#    --skip-tests skips it.
# 3. Runs `trenchtwin demo --out DIR` (default out/demo) on the synthetic demo scene
#    (seeded, deterministic). Produces: report.pdf, report.html, analysis.json, trench.geojson,
#    drawing.dxf, sections.csv, profile.csv, utilities.csv and the classified point
#    cloud as classified.ply / classified.las / classified.laz.
# 4. Prints the paths produced. With --serve it also starts the package's own API + viewer
#    server (`trenchtwin serve`) on 127.0.0.1:PORT (default 8080) in the foreground;
#    stop it with Ctrl-C. The viewer then fetches the demo data at /api/... and the
#    demo outputs are browsable at the printed paths.
#
# Environment: PYTHON=/path/to/python3.12 forces the interpreter used to create the venv.
# Works with the bash 3.2 that ships with macOS (no bash 4 features).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
BIN="$VENV/bin"
OUT="out/demo"
PORT="8080"
RUN_TESTS=1
SERVE=0

usage() {
  sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
  echo "make_demo: error: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-tests) RUN_TESTS=0 ;;
    --serve) SERVE=1 ;;
    --out)
      [ $# -ge 2 ] || die "--out needs a directory"
      OUT="$2"
      shift
      ;;
    --port)
      [ $# -ge 2 ] || die "--port needs a number"
      PORT="$2"
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *) die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done

case "$PORT" in
  '' | *[!0-9]*) die "--port must be a number, got '$PORT'" ;;
esac
if [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65535 ]; then
  die "--port must be between 1024 and 65535, got $PORT"
fi

# Resolve OUT against the repository root unless it is absolute.
case "$OUT" in
  /*) OUT_ABS="$OUT" ;;
  *) OUT_ABS="$ROOT/$OUT" ;;
esac

step() {
  printf '\n==> %s\n' "$*"
}

# ---------------------------------------------------------------------------------------- venv
find_python() {
  if [ -n "${PYTHON:-}" ]; then
    echo "$PYTHON"
    return 0
  fi
  local p
  for p in python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 &&
      "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      command -v "$p"
      return 0
    fi
  done
  return 1
}

if [ ! -x "$BIN/python" ]; then
  step "Creating $VENV"
  if command -v uv >/dev/null 2>&1; then
    uv venv -p "${PYTHON:-3.12}" "$VENV"
  else
    PY="$(find_python)" || die "Python >= 3.10 not found. Install one or set PYTHON=/path/to/python3.12."
    "$PY" -m venv "$VENV"
  fi
fi

if [ ! -x "$BIN/trenchtwin" ] || [ ! -x "$BIN/pytest" ]; then
  step "Installing trenchtwin with dev extras into $VENV"
  if command -v uv >/dev/null 2>&1; then
    (cd "$ROOT" && uv pip install -p "$BIN/python" -e ".[dev]")
  else
    "$BIN/python" -m pip install --upgrade pip
    (cd "$ROOT" && "$BIN/python" -m pip install -e ".[dev]")
  fi
fi

"$BIN/python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' ||
  die "$VENV uses Python < 3.10; delete it and rerun (or set PYTHON=/path/to/python3.12)."

port_free() {
  "$BIN/python" -c 'import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()' "$1"
}

# Fail early, before the slow steps, if --serve cannot bind its port.
if [ "$SERVE" -eq 1 ] && ! port_free "$PORT"; then
  die "port $PORT is busy; pick another with --port"
fi

# ---------------------------------------------------------------------------------------- tests
if [ "$RUN_TESTS" -eq 1 ]; then
  step "Running the quick test suite (-m 'not slow')"
  if ! (cd "$ROOT" && "$BIN/pytest" -q -m "not slow"); then
    die "tests failed; fix them first or rerun with --skip-tests to demo anyway"
  fi
else
  step "Skipping tests (--skip-tests)"
fi

# ---------------------------------------------------------------------------------------- demo
# Remove previous outputs so stale legacy files cannot linger next to the new ones.
step "Running the synthetic demo into $OUT_ABS"
rm -rf "$OUT_ABS"
(cd "$ROOT" && "$BIN/trenchtwin" demo --out "$OUT_ABS")

for f in report.html analysis.json trench.geojson drawing.dxf sections.csv profile.csv \
  utilities.csv classified.ply classified.las classified.laz; do
  [ -s "$OUT_ABS/$f" ] || die "expected output $OUT_ABS/$f is missing or empty"
done

# ---------------------------------------------------------------------------------------- done
step "Done. Produced files in $OUT_ABS"
for f in "$OUT_ABS"/*; do
  echo "  $f"
done

if [ "$SERVE" -eq 1 ]; then
  port_free "$PORT" || die "port $PORT became busy; pick another with --port"
  step "Serving the API + viewer on http://127.0.0.1:$PORT (Ctrl-C to stop)"
  echo "  Viewer     : http://127.0.0.1:$PORT/"
  echo "  API docs   : http://127.0.0.1:$PORT/api/docs"
  echo "  Demo output: $OUT_ABS"
  cd "$ROOT"
  exec "$BIN/trenchtwin" serve --host 127.0.0.1 --port "$PORT"
else
  echo
  echo "  Start the API + viewer with:"
  echo "    $BIN/trenchtwin serve --host 127.0.0.1 --port $PORT"
  echo "  (or rerun this script with --skip-tests --serve)"
fi
