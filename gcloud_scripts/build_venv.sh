#!/usr/bin/env bash
# Google Cloud (IVIA JIT cluster) version of scripts/build_venv.sh: builds the venv on the project disk,
# /projects/<jit id>/venvs/semproj, from requirements.txt. Run on the login node, from anywhere:
#     bash gcloud_scripts/build_venv.sh
# Not $HOME: it is small and shared by everyone on the login VM. Needs uv in ~/.local/bin; only the
# system Python 3.8 has pip there:
#     python3 -m pip download uv --no-deps -d /tmp/uv && cd /tmp/uv && python3 -m zipfile -e uv-*.whl x \
#         && mkdir -p ~/.local/bin && cp x/*/scripts/uv ~/.local/bin/ && chmod +x ~/.local/bin/uv
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="${PROJECT_ROOT}/requirements.txt"
JIT_ID=${IVIA_JIT_PROJECT:-active-grace-5160}
VENV_ROOT=${VENV_ROOT:-/projects/${JIT_ID}/venvs}
VENV="${VENV_ROOT}/semproj"
PY=$(sed -n 's/^# python: *//p' "${LOCK}")

export PATH="${HOME}/.local/bin:${PATH}"
# Same filesystem as the venvs, so uv hardlinks files instead of copying them.
export UV_CACHE_DIR="${VENV_ROOT}/.uv-cache"
export UV_LINK_MODE=hardlink
# uv-managed Pythons on the project disk too, so job VMs see the venv's interpreter.
export UV_PYTHON_INSTALL_DIR="${VENV_ROOT}/.uv-python"

uv python install "${PY}"
mkdir -p "${VENV_ROOT}"
rm -rf "${VENV}"
uv venv --python "${PY}" --prompt semproj "${VENV}"
uv pip install --python "${VENV}/bin/python" --no-deps -r "${LOCK}"
uv pip check --python "${VENV}/bin/python" || echo "WARNING: uv pip check reported problems (see above)" >&2
echo "Built ${VENV}. Activate with: source ${VENV}/bin/activate"
