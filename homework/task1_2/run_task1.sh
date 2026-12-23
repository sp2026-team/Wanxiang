#!/usr/bin/env bash
set -euo pipefail

# Run Task 1 reproduction from the repository root or anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PKG_DIR="${REPO_ROOT}/packages/energy-expert"

if [ -x "${PKG_DIR}/.venv/bin/python" ]; then
  PYTHON="${PKG_DIR}/.venv/bin/python"
elif [ -x "${PKG_DIR}/.venv/Scripts/python.exe" ]; then
  PYTHON="${PKG_DIR}/.venv/Scripts/python.exe"
else
  PYTHON="python"
fi

echo "Using Python: ${PYTHON}"
"${PYTHON}" "${SCRIPT_DIR}/run_task1.py"
