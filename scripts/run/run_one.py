#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from scripts.utils.parse_time import parse_time_lines
from scripts.utils.stats import reduce_samples, std_samples


def die(msg: str, code: int = 1) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_cmd(cmd: List[str], env: Dict[str, str], timeout_s: int, cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout_s,
        cwd=cwd,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defaults", default="configs/defaults.yaml")
    ap.add_argument("--suite", default="configs/suite.yaml")

    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--toolchain", required=True)

    # params passed as repeated key=value
    ap.add_argument("--param", action="append", default=[], help="key=value (repeatable)")

    args = ap.parse_args()

    defaults = load_yaml(args.defaults)
    suite = load_yaml(args.suite)

    bcfg = suite["benchmarks"].get(args.benchmark)
    if not bcfg:
        die(f"unknown benchmark: {args.benchmark}")

    bench_path = bcfg["path"]
    run_script = bcfg.get("run_script", "run.sh")
    build_script = bcfg.get("build_script", None)

    reducer = bcfg.get("reducer", defaults["defaults"]["reducer"])
    include_std = bool(bcfg.get("include_std", defaults["defaults"]["include_std"]))
    runs = int(bcfg.get("runs", defaults["defaults"]["runs"]))
    timeout_s = int(bcfg.get("timeout_s", defaults["defaults"]["timeout_s"]))

    metrics: List[str] = list(bcfg.get("metrics", []))
    if not metrics:
        die(f"benchmark {args.benchmark} has empty metrics list")

    # Parse params key=value
    params: Dict[str, str] = {}
    for kv in args.param:
        if "=" not in kv:
            die(f"bad --param '{kv}', expected key=value")
        k, v = kv.split("=", 1)
        params[k.strip()] = v.strip()

    # Environment contract for benchmark scripts
    env = dict(os.environ)
    env["BENCHMARK"] = args.benchmark
    env["VARIANT"] = args.variant
    env["TOOLCHAIN"] = args.toolchain
    env["REDUCER"] = reducer
    env["RUNS"] = str(runs)

    # Params
    for k, v in params.items():
        env[f"PARAM_{k.upper()}"] = v

    # Pass metric expectations so scripts can sanity-check too if desired
    env["METRICS"] = ",".join(metrics)

    cwd = bench_path

    # Optional build
    if build_script:
        build_path = str(Path(bench_path) / build_script)
        if Path(build_path).exists():
            p = run_cmd(["bash", build_script], env=env, timeout_s=timeout_s, cwd=cwd)
            if p.returncode != 0:
                die(f"build failed:\n{p.stderr}\n{p.stdout}")
        else:
            die(f"build_script configured but not found: {build_script}")

    # Run repeatedly and collect per-metric samples
    samples: Dict[str, List[float]] = {m: [] for m in metrics}

    run_path = str(Path(bench_path) / run_script)
    if not Path(run_path).exists():
        die(f"run_script not found: {run_path}")

    for i in range(runs):
        env["RUN_INDEX"] = str(i)
        p = run_cmd(["bash", run_script], env=env, timeout_s=timeout_s, cwd=cwd)
        if p.returncode != 0:
            die(f"run failed (i={i}) exit={p.returncode}\nSTDERR:\n{p.stderr}\nSTDOUT:\n{p.stdout}")

        parsed = parse_time_lines(p.stdout.splitlines())

        # Enforce that all configured metrics appear
        missing = [m for m in metrics if m not in parsed]
        if missing:
            die(
                f"missing TIME keys in run i={i}: {missing}\n"
                f"Expected metrics: {metrics}\n"
                f"--- STDOUT ---\n{p.stdout}\n"
                f"--- STDERR ---\n{p.stderr}\n"
            )

        for m in metrics:
            samples[m].append(parsed[m])

    # Aggregate
    row: Dict[str, Any] = {}
    row["benchmark"] = args.benchmark
    row["variant"] = args.variant
    row["toolchain"] = args.toolchain
    row["runs"] = runs
    row["reducer"] = reducer

    # Include params in row
    for k, v in params.items():
        row[k] = v

    # Add metric aggregates with short suffixes
    # e.g., off_med, off_mean, off_std
    agg_suffix = "med" if reducer == "median" else "mean"

    for m in metrics:
        row[f"{m}_{agg_suffix}"] = reduce_samples(samples[m], reducer)
        if include_std:
            row[f"{m}_std"] = std_samples(samples[m])

    # Print as YAML-ish dict to stdout (run_suite will parse JSON later if needed)
    # For now we just print key=val lines; run_suite will call run_one as a module later.
    for k, v in row.items():
        print(f"ROW {k}={v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())