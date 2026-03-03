#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
EXE="${ROOT}/build/graphgen_${TOOLCHAIN}_${VARIANT}.out"

if [[ ! -x "${EXE}" ]]; then
  echo "Executable not found; did you build? ${EXE}" >&2
  exit 2
fi

GRAPH="${PARAM_GRAPH:-graphs/g1_chain.json}"
BYTES="${PARAM_BYTES:-1024}"
NUM_BUF="${PARAM_NUM_BUF:-64}"

"${EXE}" --graph "${ROOT}/${GRAPH}" --bytes "${BYTES}" --num-buf "${NUM_BUF}"