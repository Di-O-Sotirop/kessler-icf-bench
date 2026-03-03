#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any

import yaml

## RUN AS: 
# python3 scripts/smoke/run_gate4_manyargs.py --num-buf 128 --bytes 1024 --info 64 --icf-marker ICF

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


def make_env(tc: Dict[str, Any], defaults: Dict[str, Any], info_level: int) -> Dict[str, str]:
    env = dict(os.environ)
    llvm_root = tc["llvm"]["root"]
    cuda_root = tc["cuda"]["root"]
    host_lib = tc["llvm"]["host_lib_dir"]

    env["PATH"] = f"{llvm_root}/bin:{cuda_root}/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{host_lib}:" + env.get("LD_LIBRARY_PATH", "")

    env["OMP_TARGET_OFFLOAD"] = tc.get("openmp", {}).get("omp_target_offload", "MANDATORY")
    env["LIBOMPTARGET_INFO"] = str(info_level)

    extra = tc.get("env", {}).get("extra", {}) or {}
    for k, v in extra.items():
        env[str(k)] = str(v)

    return env


def build(tc: Dict[str, Any], defaults: Dict[str, Any], src: str, out: Path) -> None:
    clangxx = tc["llvm"]["clangxx"]
    cuda_root = tc["cuda"]["root"]
    arch = tc["cuda"]["arch"]
    triple = tc["openmp"]["target_triple"]
    host_lib = tc["llvm"]["host_lib_dir"]

    cmd = [
        clangxx,
        "-O2", "-g",
        "-fopenmp",
        f"-fopenmp-targets={triple}",
        f"--offload-arch={arch}",
        f"--cuda-path={cuda_root}",
        f"-Wl,-rpath={host_lib}",
        src,
        "-o", str(out),
    ]
    env = make_env(tc, defaults, info_level=0)
    p = run(cmd, env=env, timeout_s=int(defaults["defaults"]["timeout_s"]))
    if p.returncode != 0:
        die(f"build failed: {tc.get('name')}\nCMD: {' '.join(cmd)}\n---\n{p.stderr}")
    ok(f"built {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="configs/toolchains/baseline.yaml")
    ap.add_argument("--icf", default="configs/toolchains/icf.yaml")
    ap.add_argument("--defaults", default="configs/defaults.yaml")
    ap.add_argument("--src", default="tests/smoke/omp_manyargs_smoke.cpp")
    ap.add_argument("--outdir", default="build/smoke")
    ap.add_argument("--num-buf", type=int, default=64)
    ap.add_argument("--bytes", type=int, default=1024)
    ap.add_argument("--info", type=int, default=32)  # raise verbosity for signal
    ap.add_argument("--icf-marker", default="ICF", help="string to look for in ICF stderr/stdout")
    args = ap.parse_args()

    defaults = load_yaml(args.defaults)
    tc_base = load_yaml(args.baseline)
    tc_icf = load_yaml(args.icf)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    exe_base = outdir / "omp_manyargs_baseline"
    exe_icf = outdir / "omp_manyargs_icf"

    print("== Gate 4: build manyargs ==")
    build(tc_base, defaults, args.src, exe_base)
    build(tc_icf, defaults, args.src, exe_icf)

    print("\n== Gate 4: run manyargs (baseline) ==")
    env_base = make_env(tc_base, defaults, info_level=args.info)
    p0 = run([str(exe_base), str(args.num_buf), str(args.bytes)],
             env=env_base, timeout_s=int(defaults["defaults"]["timeout_s"]))
    print(p0.stdout, end="")
    if p0.stderr:
        print(p0.stderr, end="", file=sys.stderr)
    if p0.returncode != 0 or "[MANYARGS PASS]" not in p0.stdout:
        die("baseline manyargs run failed")

    print("\n== Gate 4: run manyargs (icf) ==")
    env_icf = make_env(tc_icf, defaults, info_level=args.info)
    p1 = run([str(exe_icf), str(args.num_buf), str(args.bytes)],
             env=env_icf, timeout_s=int(defaults["defaults"]["timeout_s"]))
    print(p1.stdout, end="")
    if p1.stderr:
        print(p1.stderr, end="", file=sys.stderr)
    if p1.returncode != 0 or "[MANYARGS PASS]" not in p1.stdout:
        die("icf manyargs run failed")

    # Signal check: prefer explicit ICF marker if your runtime prints it.
    combo = (p1.stdout or "") + "\n" + (p1.stderr or "")
    if args.icf_marker and args.icf_marker not in combo:
        print(f"[WARN] Did not find ICF marker '{args.icf_marker}'.", file=sys.stderr)
        print("[WARN] If your ICF runtime doesn't print a marker, we will switch to checking transfer counts.", file=sys.stderr)
    else:
        ok(f"Observed ICF marker '{args.icf_marker}' in ICF run output.")

    print("\n== Gate 4 DONE ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())