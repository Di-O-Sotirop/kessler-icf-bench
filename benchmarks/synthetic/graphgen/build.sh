#!/usr/bin/env bash
set -euo pipefail

# Contract from runner:
#  TOOLCHAIN={baseline|icf}
#  VARIANT={baseline|kessler_tf|manual_tf|icf}
#  PARAM_GRAPH=graphs/...
#  PARAM_BYTES=...
#  PARAM_NUM_BUF=...
#
# For now: build one executable per (toolchain,variant) only.
# Graph + sizes are runtime args.

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="${ROOT}/src/graphgen_toy.cpp"
OUTDIR="${ROOT}/build"
mkdir -p "${OUTDIR}"

# Load toolchain config (we’ll keep it dead-simple now: use your installed clang++)
if [[ "${TOOLCHAIN}" == "baseline" ]]; then
  LLVM_ROOT="/home/dsotiropoulos/workspace_compiler/llvm-project/install"
elif [[ "${TOOLCHAIN}" == "icf" ]]; then
  LLVM_ROOT="/home/dsotiropoulos/workspace_compiler/llvm-project-icf-2/install"
else
  echo "Unknown TOOLCHAIN=${TOOLCHAIN}" >&2
  exit 2
fi

CLANGXX="${LLVM_ROOT}/bin/clang++"
CUDA_ROOT="/usr/local/cuda-12"
ARCH="sm_61"
TRIPLE="nvptx64-nvidia-cuda"
HOST_LIB="${LLVM_ROOT}/lib/x86_64-unknown-linux-gnu"

EXE="${OUTDIR}/graphgen_${TOOLCHAIN}_${VARIANT}.out"

"${CLANGXX}" -O3 -g \
  -fopenmp -fopenmp-targets="${TRIPLE}" --offload-arch="${ARCH}" --cuda-path="${CUDA_ROOT}" \
  -Wl,-rpath="${HOST_LIB}" \
  "${SRC}" -o "${EXE}"

echo "Built ${EXE}" >&2