#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any

import yaml


def die(msg: str, code: int = 1) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(cmd: list[str], env: Dict[str, str], timeout_s: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout_s,
    )


def make_env(tc: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, str]:
    env = dict(os.environ)

    llvm_root = tc["llvm"]["root"]
    cuda_root = tc["cuda"]["root"]
    host_lib = tc["llvm"]["host_lib_dir"]

    env["PATH"] = f"{llvm_root}/bin:{cuda_root}/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{host_lib}:" + env.get("LD_LIBRARY_PATH", "")

    # Mandatory offload: fail if device not available.
    env["OMP_TARGET_OFFLOAD"] = tc.get("openmp", {}).get("omp_target_offload", "MANDATORY")

    # Minimal visibility to confirm offload path is engaged.
    libomptarget_info = str(defaults.get("logging", {}).get("libomptarget_info", 0))
    env.setdefault("LIBOMPTARGET_INFO", libomptarget_info)

    # Apply toolchain-specific extras (ICF knobs later)
    extra = tc.get("env", {}).get("extra", {}) or {}
    for k, v in extra.items():
        env[str(k)] = str(v)

    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toolchain", required=True, help="configs/toolchains/{baseline,icf}.yaml")
    ap.add_argument("--defaults", default="configs/defaults.yaml")
    ap.add_argument("--src", default="tests/smoke/omp_offload_smoke.cpp")
    ap.add_argument("--outdir", default="build/smoke")
    args = ap.parse_args()

    tc = load_yaml(args.toolchain)
    defaults = load_yaml(args.defaults)

    name = tc.get("name", "<unnamed>")
    clangxx = tc["llvm"]["clangxx"]
    cuda_root = tc["cuda"]["root"]
    arch = tc["cuda"]["arch"]
    triple = tc["openmp"]["target_triple"]
    host_lib = tc["llvm"]["host_lib_dir"]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    exe = outdir / f"omp_offload_smoke_{name}"

    cflags = [
        "-O2",
        "-g",
        "-fopenmp",
        f"-fopenmp-targets={triple}",
        f"--offload-arch={arch}",
        f"--cuda-path={cuda_root}",
    ]

    # Prefer rpath (as your Makefile does) to reduce LD_LIBRARY surprises.
    ldflags = [f"-Wl,-rpath={host_lib}"]

    # --- Gate 2: build ---
    cmd = [clangxx, *cflags, *ldflags, args.src, "-o", str(exe)]
    env = make_env(tc, defaults.get("defaults", {}) | defaults)

    print(f"== Gate 2: build smoke ({name}) ==")
    p = run(cmd, env=env, timeout_s=int(defaults["defaults"]["timeout_s"]))
    if p.returncode != 0:
        die(f"build failed ({name})\nCMD: {' '.join(cmd)}\n---STDERR---\n{p.stderr}\n---STDOUT---\n{p.stdout}")

    ok(f"built: {exe}")

    # --- Gate 3: run ---
    print(f"\n== Gate 3: run smoke ({name}) ==")
    p = run([str(exe)], env=env, timeout_s=int(defaults["defaults"]["timeout_s"]))
    print(p.stdout, end="")
    if p.stderr:
        print(p.stderr, end="", file=sys.stderr)

    if p.returncode != 0:
        die(f"run failed ({name}) exit={p.returncode}")

    if "[SMOKE PASS]" not in p.stdout:
        die(f"did not observe PASS marker in stdout ({name})")

    ok(f"smoke run PASS ({name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())