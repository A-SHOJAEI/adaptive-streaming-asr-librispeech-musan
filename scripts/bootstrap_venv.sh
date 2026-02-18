#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "error: ${PYTHON_BIN} not found" >&2
  exit 1
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "Creating virtual environment at ${VENV_DIR} (without pip)..."
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [ ! -x "${VENV_DIR}/bin/pip" ]; then
  echo "Bootstrapping pip via get-pip.py..."
  GET_PIP_PATH="${VENV_DIR}/get-pip.py"
  GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "${GET_PIP_URL}" -o "${GET_PIP_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "${GET_PIP_URL}" -O "${GET_PIP_PATH}"
  else
    "${PYTHON_BIN}" - <<'PY' "${GET_PIP_URL}" "${GET_PIP_PATH}"
import pathlib
import sys
import urllib.request

url = sys.argv[1]
out = pathlib.Path(sys.argv[2])
with urllib.request.urlopen(url, timeout=60) as response:
    out.write_bytes(response.read())
PY
  fi

  "${VENV_DIR}/bin/python" "${GET_PIP_PATH}"
  rm -f "${GET_PIP_PATH}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel

if [ -f requirements.txt ]; then
  "${VENV_DIR}/bin/pip" install -r requirements.txt
fi
