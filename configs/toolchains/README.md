# Toolchains (Baseline vs ICF)

This project supports multiple LLVM+OpenMP-offload toolchains via YAML descriptors.

## Files
- `configs/toolchains/baseline.yaml`
- `configs/toolchains/icf.yaml`

Each file declares:
- LLVM install root + `clang` / `clang++`
- Host OpenMP runtime library directory (`host_lib_dir`)
- CUDA root + target arch (e.g., `sm_61`)
- OpenMP offload target triple (`nvptx64-nvidia-cuda`)
- Environment overrides (`env.extra`) for runtime knobs

## Conventions
- No module system is assumed by default.
- Scripts should set:
  - `PATH` to include `llvm/bin` and `cuda/bin`
  - `LD_LIBRARY_PATH` to include `llvm/host_lib_dir` (or rely on rpath when building)
  - `OMP_TARGET_OFFLOAD=MANDATORY` for smoke tests
  - `LIBOMPTARGET_INFO` from `configs/defaults.yaml` (or override per run)