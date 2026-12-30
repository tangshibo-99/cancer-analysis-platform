#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python="${PHASE2_PYTHON:-.venv-phase2/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1
if [[ ! -x "$python" ]]; then
    echo 'Missing phase II environment. See docs/phase2/README.md for installation.' >&2
    exit 1
fi
if [[ "$(uname -s)" == Darwin ]]; then
    libs="$("$python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/sklearn/.dylibs"
    export DYLD_FALLBACK_LIBRARY_PATH="$libs:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib}:/usr/lib"
fi
if [[ "${1:-}" == "--phase4" ]]; then
    shift
    exec "$python" -u -m tumorml.hgf "$@"
fi
if [[ "${1:-}" == "--phase3" ]]; then
    shift
    exec "$python" -u -m tumorml.hospital "$@"
fi
if [[ "${1:-}" == "--test" ]]; then
    shift
    exec "$python" -m pytest "$@"
fi
if [[ "${1:-}" == "--ablation" ]]; then
    shift
    exec "$python" -u -m tumorml.ablation "$@"
fi
exec "$python" -u -m tumorml.early "$@"
