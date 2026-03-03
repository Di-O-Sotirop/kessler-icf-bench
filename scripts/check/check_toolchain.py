#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import yaml

# Gate 1: discovery-only checks (no compilation output is required, but we do a dry-run)
# Validates:
# - paths exist
# - clang is runnable
# - CUDA tools reachable
# - offload driver pipeline is configured (via -### dry-run)

### RUN FROM PROJECT ROOT
# python3 scripts/check/check_toolchain.py --toolchain configs/toolchains/icf.yaml
# python3 scripts/check/check_toolchain.py --toolchain configs/toolchains/baseline.yaml


def die(msg: str, code: int = 1) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def run(cmd: list[str], env: Dict[str, str] | None = None) -> Tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return p.returncode, p.stdout, p.stderr


def require_path(p: str, label: str) -> None:
    if not p:
        die(f"{label} is empty")
    if not Path(p).exists():
        die(f"{label} does not exist: {p}")
    ok(f"{label} exists: {p}")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_env(tc: Dict[str, Any]) -> Dict[str, str]:
    env = dict(os.environ)

    llvm_root = tc["llvm"]["root"]
    cuda_root = tc["cuda"]["root"]
    host_lib = tc["llvm"]["host_lib_dir"]

    # Ensure selected toolchain is used regardless of ambient PATH.
    env["PATH"] = f"{llvm_root}/bin:{cuda_root}/bin:" + env.get("PATH", "")
    # Runtime loader should find the host OpenMP libs.
    env["LD_LIBRARY_PATH"] = f"{host_lib}:" + env.get("LD_LIBRARY_PATH", "")

    # Apply user-provided extra env (optional)
    extra = tc.get("env", {}).get("extra", {}) or {}
    for k, v in extra.items():
        env[str(k)] = str(v)

    # Enforce mandatory offload in checks (can be overridden later)
    omp = tc.get("openmp", {}) or {}
    env.setdefault("OMP_TARGET_OFFLOAD", str(omp.get("omp_target_offload", "MANDATORY")))

    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toolchain", required=True, help="Path to toolchain yaml (baseline.yaml / icf.yaml)")
    args = ap.parse_args()

    tc = load_yaml(args.toolchain)

    name = tc.get("name", "<unnamed>")
    print(f"== Gate 1: toolchain discovery check: {name} ==")

    # --- Required fields ---
    llvm_root = tc["llvm"]["root"]
    clang = tc["llvm"]["clang"]
    clangxx = tc["llvm"]["clangxx"]
    host_lib = tc["llvm"]["host_lib_dir"]

    cuda_root = tc["cuda"]["root"]
    arch = tc["cuda"]["arch"]
    triple = tc["openmp"]["target_triple"]
    cuda_path_flag = f"--cuda-path={cuda_root}"

    # --- Existence checks ---
    require_path(llvm_root, "llvm.root")
    require_path(clang, "llvm.clang")
    require_path(clangxx, "llvm.clangxx")
    require_path(host_lib, "llvm.host_lib_dir")

    require_path(cuda_root, "cuda.root")
    require_path(f"{cuda_root}/bin/ptxas", "cuda.ptxas (expected at CUDA root)")

    # --- Runnable checks ---
    env = make_env(tc)

    rc, out, err = run([clang, "--version"], env=env)
    if rc != 0:
        die(f"clang --version failed\n{err}")
    ok("clang --version runs")

    rc, out, err = run([clang, "-print-resource-dir"], env=env)
    if rc != 0:
        die(f"clang -print-resource-dir failed\n{err}")
    ok(f"clang resource dir: {out.strip()}")

    # --- Offload pipeline dry-run (-### prints to stderr) ---
    # We do not require successful assembly/ptxas output; we only validate configuration.
    test_src = r"""
    #include <cstdio>
    int main() {
      int x = 1;
      #pragma omp target map(tofrom:x)
      { x += 41; }
      std::printf("x=%d\n", x);
      return 0;
    }
    """
    tmp = Path("/tmp/omp_offload_gate1.cpp")
    tmp.write_text(test_src, encoding="utf-8")

    cmd = [
        clangxx,
        "-O2",
        "-fopenmp",
        f"-fopenmp-targets={triple}",
        f"--offload-arch={arch}",
        cuda_path_flag,
        "-###",
        str(tmp),
        "-o",
        "/tmp/omp_offload_gate1.out",
    ]
    rc, out, err = run(cmd, env=env)

    # -### output is in stderr for clang; rc may be 0 or non-zero depending on toolchain quirks.
    text = (out or "") + "\n" + (err or "")
    # Validate key invariants exist in the driver plan.
    arch_markers = [
        f"--offload-arch={arch}",
        f'-target-cpu "{arch}"',
        f"--gpu-name \"{arch}\"",
        f"arch={arch}",
    ]
    if not any(m in text for m in arch_markers):
        die(
            "dry-run does not show offload arch in any expected form.\n"
            f"Expected one of: {arch_markers}\n"
            f"Command:\n{shlex.join(cmd)}\n---\n{text}"
        )
    ok(f"dry-run shows arch={arch} (via cc1/ptxas/packager)")

    if triple not in text:
        die(f"dry-run does not mention target triple {triple}\nCommand:\n{shlex.join(cmd)}\n---\n{text}")
    ok(f"dry-run mentions target triple {triple}")

    if cuda_root not in text:
        die(f"dry-run does not mention CUDA root {cuda_root}\nCommand:\n{shlex.join(cmd)}\n---\n{text}")
    ok(f"dry-run mentions CUDA root {cuda_root}")

    print("\n== Gate 1 PASS ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())