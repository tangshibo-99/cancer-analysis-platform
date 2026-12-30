#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--legacy" || "${1:-}" =~ ^[0-9]+$ ]]; then
  if [[ "$1" == "--legacy" ]]; then shift; fi
  echo '旧 R 界面仅供参考，未接入 Python 结果。' >&2
  exec bash scripts/run_legacy.sh "$@"
fi
PYTHON_BIN="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then PYTHON_BIN=.venv/bin/python; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 ]]; then set -- --download; fi
exec "$PYTHON_BIN" -m tumorml "$@"
