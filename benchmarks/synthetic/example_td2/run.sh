#!/usr/bin/env bash
set -euo pipefail

# Example wrapper that simulates your desired metrics.
# Replace with the real executable later.

# Benchmark-provided warmup would happen inside the executable in real code.
# Here we just output fake numbers based on params.

bytes="${PARAM_BYTES:-1024}"
num_buf="${PARAM_NUM_BUF:-64}"

# Emit required TIME keys
echo "TIME enter=0.001"
echo "TIME k0=0.002"
echo "TIME k1=0.003"
echo "TIME exit=0.0015"
echo "TIME td=0.0075"

echo "OK example_td2 bytes=${bytes} num_buf=${num_buf} (variant=${VARIANT} toolchain=${TOOLCHAIN})" 1>&2