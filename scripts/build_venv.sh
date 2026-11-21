#!/usr/bin/env bash
# Build (or rebuild from scratch) the project's Python venv at ~/venvs/semproj from requirements.txt.
#     bash scripts/build_venv.sh
# Python comes from uv (no module or conda needed); packages are installed at exactly the pinned
# versions with --no-deps, then checked. Needs uv in ~/.local/bin:
#     python3 -m pip download uv --no-deps -d /tmp/uv && unzip -j /tmp/uv/uv-*.whl '*/scripts/uv' -d ~/.local/bin
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="${PROJECT_ROOT}/requirements.txt"
VENV_ROOT=${VENV_ROOT:-${HOME}/venvs}
VENV="${VENV_ROOT}/semproj"
PY=$(sed -n 's/^# python: *//p' "${LOCK}")

export PATH="${HOME}/.local/bin:${PATH}"
# Same filesystem as the venvs, so uv hardlinks files instead of copying them (home has a file-count quota).
export UV_CACHE_DIR="${VENV_ROOT}/.uv-cache"
export UV_LINK_MODE=hardlink
if type module &>/dev/null; then module load eth_proxy; fi

uv python install "${PY}"
mkdir -p "${VENV_ROOT}"
rm -rf "${VENV}"
uv venv --python "${PY}" --prompt semproj "${VENV}"
uv pip install --python "${VENV}/bin/python" --no-deps -r "${LOCK}"
uv pip check --python "${VENV}/bin/python" || echo "WARNING: uv pip check reported problems (see above)" >&2
echo "Built ${VENV}. Activate with: source ${VENV}/bin/activate"
