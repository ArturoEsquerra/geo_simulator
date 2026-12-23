#!/usr/bin/env bash
# Print the path of a Python that can run this skill, creating one if needed.
#
#   PY="$(bash scripts/ensure_env.sh)"
#
# stdout is ONLY the interpreter path; progress and errors go to stderr.
# A usable Python imports geo_simulator (>= MIN_VERSION), meridian_geox and
# pyreadr. The first run builds a virtualenv (about 3-6 minutes, ~1 GB because
# of JAX); every later run returns immediately.
#
# Environment overrides:
#   GEO_SIM_VENV     where the virtualenv lives
#                    (default ~/.cache/geo-experiment-simulator/venv)
#   GEO_SIM_PACKAGE  what to pip install for geo_simulator
#                    (default: the GitHub repo; set to a local path to develop)
set -euo pipefail

MIN_VERSION="0.2.2"
VENV="${GEO_SIM_VENV:-$HOME/.cache/geo-experiment-simulator/venv}"
PKG="${GEO_SIM_PACKAGE:-git+https://github.com/ArturoEsquerra/geo_simulator.git}"

log() { echo "[ensure_env] $*" >&2; }

# Run from a neutral directory with -P so that a folder in the user's
# workspace (e.g. calendar/) cannot shadow the standard library.
usable() {
  (cd /tmp && "$1" -P - >/dev/null 2>&1 <<PYEOF
import sys
assert sys.version_info >= (3, 10)
import geo_simulator, meridian_geox, pyreadr
need = tuple(int(x) for x in "$MIN_VERSION".split("."))
have = tuple(int(x) for x in geo_simulator.__version__.split(".")[:3])
assert have >= need, have
PYEOF
  )
}

candidates=()
[ -n "${VIRTUAL_ENV:-}" ] && candidates+=("$VIRTUAL_ENV/bin/python3")
candidates+=(".venv/bin/python3" "$VENV/bin/python3")
for name in python3 python3.12 python3.11 python3.10; do
  path="$(command -v "$name" 2>/dev/null || true)"
  [ -n "$path" ] && candidates+=("$path")
done

for cand in "${candidates[@]}"; do
  [ -x "$cand" ] || continue
  if usable "$cand"; then echo "$cand"; exit 0; fi
done

# ---- bootstrap -----------------------------------------------------------
base=""
for name in python3 python3.12 python3.11 python3.10; do
  path="$(command -v "$name" 2>/dev/null || true)"
  [ -n "$path" ] || continue
  if "$path" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then base="$path"; break; fi
done
if [ -z "$base" ]; then
  log "Python 3.10 or newer is required and none was found on PATH."
  exit 1
fi

log "Creating $VENV with $("$base" --version 2>&1) (first run only; several minutes)."
mkdir -p "$(dirname "$VENV")"
if [ ! -x "$VENV/bin/python3" ]; then
  "$base" -m venv "$VENV" 2>/dev/null || {
    # Debian/Ubuntu without python3-venv: create without pip, then fetch pip.
    rm -rf "$VENV"
    "$base" -m venv --without-pip "$VENV"
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python3" >&2
  }
fi
"$VENV/bin/python3" -m pip install -q -U pip >&2
log "Installing meridian-geox and pyreadr..."
"$VENV/bin/python3" -m pip install -q meridian-geox pyreadr >&2
log "Installing geo_simulator from: $PKG"
"$VENV/bin/python3" -m pip install -q -U "$PKG" >&2

if usable "$VENV/bin/python3"; then
  echo "$VENV/bin/python3"
else
  log "Installed, but the imports still fail. Run:"
  log "  $VENV/bin/python3 -c 'import geo_simulator, meridian_geox, pyreadr'"
  exit 1
fi
