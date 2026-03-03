#!/usr/bin/env python3
from __future__ import annotations
# python3 -m scripts.run.run_suite   --defaults configs/defaults.yaml   --suite configs/suite.yaml   --out results/csv/suite.csv
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from scripts.utils.parse_time import parse_time_lines
from scripts.utils.stats import reduce_samples, std_samples


def die(msg: str, code: int = 1) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_cmd(cmd: List[str], env: Dict[str, str], timeout_s: int, cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout_s,
        cwd=cwd,
    )


def is_auto_metrics(mets: list[Any]) -> bool:
    return len(mets) == 1 and isinstance(mets[0], str) and mets[0].lower() == "auto"


# def expand_auto_metrics(
#     bname: str,
#     bench_path: str,
#     params: Dict[str, str],
#     mets: list[Any],
# ) -> list[str]:
def expand_auto_metrics(bname, bench_path, params, mets, kernel_cfg: Dict[str, Any]) -> list[str]:
    """
    Expand metrics=["auto"] for benchmarks that can determine metric keys pre-run.
    Currently supports graphgen by reading params["graph"] JSON and extracting kernels.
    """
    if not is_auto_metrics(mets):
        # Validate they are strings
        for m in mets:
            if not isinstance(m, str):
                die(f"benchmark '{bname}' has non-string metric key: {m!r} (type {type(m)})")
        return list(mets)

    graph_rel = params.get("graph")
    if not graph_rel:
        die(f"benchmark '{bname}' metrics=auto but no param 'graph' is set for this run")

    gp = Path(bench_path) / graph_rel
    if not gp.exists():
        die(f"benchmark '{bname}' graph file not found: {gp}")

    data = json.loads(gp.read_text(encoding="utf-8"))
    if "kernels" not in data:
        die(f"benchmark '{bname}' graph json missing 'kernels': {gp}")

    K = int(data["kernels"])
    if K <= 0:
        die(f"benchmark '{bname}' invalid kernels={K} in {gp}")

    # Kernel guard
    max_k = int(kernel_cfg.get("max_kernels", 0))  # 0 means "no cap"
    mode = str(kernel_cfg.get("kernel_mode", "total_only")).lower()
    if max_k <= 0 or K <= max_k:
        return ["enter"] + [f"k{i}" for i in range(K)] + ["exit", "td"]

    if mode == "total_only":
        # No per-kernel columns. Keep only aggregate kernel time.
        return ["enter", "kern", "exit", "td"]

    if mode == "first_n":
        # First max_k kernels + aggregate for the rest
        return ["enter"] + [f"k{i}" for i in range(max_k)] + ["krest", "exit", "td"]

    die(f"invalid kernel_mode={mode!r} (use total_only or first_n)")


def expand_params(params: Dict[str, List[Any]]) -> List[Dict[str, str]]:
    if not params:
        return [{}]
    keys = sorted(params.keys())
    vals = [params[k] for k in keys]
    out: List[Dict[str, str]] = []
    for combo in itertools.product(*vals):
        out.append({k: str(v) for k, v in zip(keys, combo)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defaults", default="configs/defaults.yaml")
    ap.add_argument("--suite", default="configs/suite.yaml")
    ap.add_argument("--out", default="results/csv/suite.csv")
    args = ap.parse_args()

    defaults = load_yaml(args.defaults)
    suite = load_yaml(args.suite)

    toolchains: List[str] = list(suite.get("toolchains", []))
    variants: List[str] = list(suite.get("variants", []))
    benches: Dict[str, Any] = dict(suite.get("benchmarks", {}))

    if not toolchains or not variants or not benches:
        die("suite.yaml must define toolchains, variants, and benchmarks")

    # --- Phase A: compute union schema before running ---
    reducer_suite = defaults["defaults"]["reducer"]
    kernel_cfg = {
        "max_kernels": int(defaults["defaults"].get("max_kernels", 0)),
        "kernel_mode": str(defaults["defaults"].get("kernel_mode", "total_only")),
    }
    any_std = False
    metrics_union: List[str] = []
    param_union: set[str] = set()

    for bname, bcfg in benches.items():
        if bcfg is None:
            die(f"benchmark '{bname}' is null in suite.yaml (bad indentation or commented body?)")
        if not isinstance(bcfg, dict):
            die(f"benchmark '{bname}' must be a mapping/dict, got {type(bcfg)}")

        bench_path = bcfg.get("path")
        if not bench_path:
            die(f"benchmark '{bname}' missing required key: path")

        mets_raw = list(bcfg.get("metrics", []))
        if not mets_raw:
            die(f"benchmark {bname} has empty metrics list")

        params_def = bcfg.get("params", {}) or {}

        # Union parameters keys (columns)
        for pk in params_def.keys():
            param_union.add(pk)

        # Union metrics (columns), with auto expansion across all graph options
        if is_auto_metrics(mets_raw):
            graphs = params_def.get("graph", [])
            if not graphs:
                die(f"benchmark '{bname}' metrics=auto but params.graph is empty (needed for schema union)")
            for g in graphs:
                expanded = expand_auto_metrics(bname, bench_path, {"graph": str(g)}, mets_raw, kernel_cfg)
                for m in expanded:
                    if m not in metrics_union:
                        metrics_union.append(m)
        else:
            for m in expand_auto_metrics(bname, bench_path, {}, mets_raw, kernel_cfg):
                if m not in metrics_union:
                    metrics_union.append(m)

        inc_std = bool(bcfg.get("include_std", defaults["defaults"]["include_std"]))
        any_std = any_std or inc_std

        b_reducer = bcfg.get("reducer", reducer_suite)
        if b_reducer != reducer_suite:
            die(f"benchmark {bname} reducer={b_reducer} differs from suite reducer={reducer_suite} (not allowed yet)")

    agg_suffix = "med" if reducer_suite == "median" else "mean"

    base_cols = list(defaults["csv"]["base_cols"])
    param_cols = sorted(param_union) if defaults["csv"].get("include_params", True) else []

    metric_cols: List[str] = []
    for m in metrics_union:
        metric_cols.append(f"{m}_{agg_suffix}")
        if any_std:
            metric_cols.append(f"{m}_std")

    header = base_cols + param_cols + metric_cols

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Phase B: run + write ---
    built: set[tuple[str, str, str]] = set()  # (bench_path, toolchain, variant)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        
        for bname, bcfg in benches.items():
            bench_path = bcfg["path"]
            run_script = bcfg.get("run_script", "run.sh")
            build_script = bcfg.get("build_script", None)

            runs = int(bcfg.get("runs", defaults["defaults"]["runs"]))
            timeout_s = int(bcfg.get("timeout_s", defaults["defaults"]["timeout_s"]))
            include_std = bool(bcfg.get("include_std", defaults["defaults"]["include_std"]))
            mets_raw = list(bcfg.get("metrics", []))
            params_list = expand_params(bcfg.get("params", {}) or {})

            for toolchain in toolchains:
                for variant in variants:
                    print(f"[INFO] building {bname}/{variant}/{toolchain}")
                    for params in params_list:
                        env = dict(os.environ)
                        env["BENCHMARK"] = bname
                        env["VARIANT"] = variant
                        env["TOOLCHAIN"] = toolchain
                        env["RUNS"] = str(runs)
                        env["REDUCER"] = reducer_suite

                        for k, v in params.items():
                            env[f"PARAM_{k.upper()}"] = v

                        cwd = bench_path

                        # Expand metrics AFTER params are known (auto depends on graph)
                        metrics = expand_auto_metrics(bname, bench_path, params, mets_raw, kernel_cfg)
                        env["METRICS"] = ",".join(metrics)

                        build_key = (bench_path, toolchain, variant)

                        if build_script and build_key not in built:
                            build_path = str(Path(bench_path) / build_script)
                            if not Path(build_path).exists():
                                die(f"build_script configured but not found: {build_path}")

                            p = run_cmd(["bash", build_script], env=env, timeout_s=timeout_s, cwd=cwd)
                            if p.returncode != 0:
                                die(f"build failed for {bname}/{variant}/{toolchain}\n{p.stderr}\n{p.stdout}")

                            built.add(build_key)

                        run_path = str(Path(bench_path) / run_script)
                        if not Path(run_path).exists():
                            die(f"run_script not found: {run_path}")

                        # Collect samples
                        samples: Dict[str, List[float]] = {m: [] for m in metrics}

                        for i in range(runs):
                            env["RUN_INDEX"] = str(i)
                            p = run_cmd(["bash", run_script], env=env, timeout_s=timeout_s, cwd=cwd)
                            if p.returncode != 0:
                                die(f"run failed for {bname}/{variant}/{toolchain}/{params} i={i}\n{p.stderr}\n{p.stdout}")

                            parsed = parse_time_lines(p.stdout.splitlines())
                            missing = [m for m in metrics if m not in parsed]
                            if missing:
                                die(
                                    f"missing TIME keys for {bname}/{variant}/{toolchain}/{params} i={i}: {missing}\n"
                                    f"Expected metrics: {metrics}\n--- STDOUT ---\n{p.stdout}\n--- STDERR ---\n{p.stderr}\n"
                                )
                            for m in metrics:
                                samples[m].append(parsed[m])

                        # Write row
                        row: Dict[str, Any] = {c: "" for c in header}
                        row["benchmark"] = bname
                        row["variant"] = variant
                        row["toolchain"] = toolchain
                        row["runs"] = runs
                        row["reducer"] = reducer_suite

                        for k, v in params.items():
                            row[k] = v

                        for m in metrics:
                            row[f"{m}_{agg_suffix}"] = reduce_samples(samples[m], reducer_suite)
                            if any_std and include_std:
                                row[f"{m}_std"] = std_samples(samples[m])

                        w.writerow(row)

    print(f"[OK] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())