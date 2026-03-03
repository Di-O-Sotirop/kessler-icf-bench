#!/usr/bin/env python3

# python3 scripts/post/derive.py \
#   --in  results/csv/suite.csv \
#   --out results/csv/suite_derived.csv

# python3 scripts/post/derive.py --in results/csv/suite.csv --out results/csv/suite_derived.csv --metric enter

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any


BASE_COLS_DEFAULT = ["benchmark", "variant", "toolchain", "runs", "reducer"]


KCOL_RE = re.compile(r"^k(\d+)_(med|mean)$")


def die(msg: str) -> None:
    raise SystemExit(f"[FAIL] {msg}")


def try_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(x: Optional[float]) -> str:
    if x is None:
        return ""
    # Keep compact but stable; you can change to "%.9g" if you prefer.
    return f"{x:.9g}"


def detect_suffix(fieldnames: List[str]) -> str:
    # Suite-wide reducer should make this uniform.
    has_med = any(n.endswith("_med") for n in fieldnames)
    has_mean = any(n.endswith("_mean") for n in fieldnames)
    if has_med and has_mean:
        # Ambiguous; prefer med but warn via failure (keeps strictness).
        die("CSV contains both *_med and *_mean columns; expected one reducer suite-wide")
    if has_med:
        return "med"
    if has_mean:
        return "mean"
    die("Could not detect metric suffix (*_med or *_mean) in CSV header")


def is_metric_col(name: str) -> bool:
    # metric columns are *_med/_mean and *_std (std is independent of reducer)
    return name.endswith("_med") or name.endswith("_mean") or name.endswith("_std")


def parse_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            die("input CSV has no header")
        rows = list(r)
        return list(r.fieldnames), rows


def write_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input suite CSV (e.g., results/csv/suite.csv)")
    ap.add_argument("--out", dest="out_csv", required=True, help="Output derived CSV")
    ap.add_argument("--base-cols", default=",".join(BASE_COLS_DEFAULT),
                    help=f"Comma-separated base cols (default: {','.join(BASE_COLS_DEFAULT)})")
    ap.add_argument("--metric", default="td", help="Metric base name used for speedups (default: td)")
    ap.add_argument("--toolchain-baseline", default="baseline", help="Baseline toolchain label (default: baseline)")
    ap.add_argument("--toolchain-icf", default="icf", help="ICF toolchain label (default: icf)")
    ap.add_argument("--variant-baseline", default="baseline", help="Baseline variant label (default: baseline)")
    ap.add_argument("--variant-kessler", default="kessler_tf", help="Kessler TF variant label (default: kessler_tf)")
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    out_path = Path(args.out_csv)

    fieldnames, rows = parse_rows(in_path)
    suffix = detect_suffix(fieldnames)

    base_cols = [c.strip() for c in args.base_cols.split(",") if c.strip()]
    for c in base_cols:
        if c not in fieldnames:
            die(f"base col '{c}' not found in CSV header")

    # Parameter columns = not base cols and not metric cols
    param_cols = [c for c in fieldnames if (c not in base_cols and not is_metric_col(c))]

    metric_col = f"{args.metric}_{suffix}"
    if metric_col not in fieldnames:
        die(f"requested metric column '{metric_col}' not found in CSV")

    # Determine available per-kernel columns for this suffix
    kcols = []
    for n in fieldnames:
        m = KCOL_RE.match(n)
        if m and m.group(2) == suffix:
            kcols.append((int(m.group(1)), n))
    kcols.sort(key=lambda t: t[0])
    kcol_names = [n for _, n in kcols]

    kern_col = f"kern_{suffix}"
    need_kern = kern_col not in fieldnames and len(kcol_names) > 0

    # Build indices for speedup lookups
    # Keys:
    #  - for spd_icf: (benchmark, variant, params...) -> toolchain -> metric
    #  - for spd_tf:  (benchmark, toolchain, params...) -> variant  -> metric
    #  - for spd_all: (benchmark, params...) -> (variant, toolchain) -> metric
    def key_bv_params(row: Dict[str, str]) -> Tuple[str, str, Tuple[str, ...]]:
        return (row["benchmark"], row["variant"], tuple(row.get(p, "") for p in param_cols))

    def key_bt_params(row: Dict[str, str]) -> Tuple[str, str, Tuple[str, ...]]:
        return (row["benchmark"], row["toolchain"], tuple(row.get(p, "") for p in param_cols))

    def key_b_params(row: Dict[str, str]) -> Tuple[str, Tuple[str, ...]]:
        return (row["benchmark"], tuple(row.get(p, "") for p in param_cols))

    idx_icf: Dict[Tuple[str, str, Tuple[str, ...]], Dict[str, float]] = {}
    idx_tf: Dict[Tuple[str, str, Tuple[str, ...]], Dict[str, float]] = {}
    idx_all: Dict[Tuple[str, Tuple[str, ...]], Dict[Tuple[str, str], float]] = {}

    for row in rows:
        v = try_float(row.get(metric_col, ""))
        if v is None:
            continue

        k1 = key_bv_params(row)
        idx_icf.setdefault(k1, {})[row["toolchain"]] = v

        k2 = key_bt_params(row)
        idx_tf.setdefault(k2, {})[row["variant"]] = v

        k3 = key_b_params(row)
        idx_all.setdefault(k3, {})[(row["variant"], row["toolchain"])] = v

    # Prepare output columns
    new_cols: List[str] = []
    if need_kern:
        new_cols.append(kern_col)
    new_cols += ["spd_icf", "spd_tf", "spd_all"]

    out_fieldnames = list(fieldnames)
    for c in new_cols:
        if c not in out_fieldnames:
            out_fieldnames.append(c)

    # Compute derived values per row
    for row in rows:
        # Derive kern if needed
        if need_kern:
            s = 0.0
            ok = False
            for kn in kcol_names:
                x = try_float(row.get(kn, ""))
                if x is None:
                    continue
                s += x
                ok = True
            row[kern_col] = fmt(s) if ok else ""

        # spd_icf: td(baseline toolchain)/td(icf toolchain) within same variant+params
        spd_icf: Optional[float] = None
        m_icf = idx_icf.get(key_bv_params(row), {})
        a = m_icf.get(args.toolchain_baseline)
        b = m_icf.get(args.toolchain_icf)
        if a is not None and b is not None and b != 0.0:
            spd_icf = a / b
        row["spd_icf"] = fmt(spd_icf)

        # spd_tf: td(variant baseline)/td(variant kessler_tf) within same toolchain+params
        spd_tf: Optional[float] = None
        m_tf = idx_tf.get(key_bt_params(row), {})
        a = m_tf.get(args.variant_baseline)
        b = m_tf.get(args.variant_kessler)
        if a is not None and b is not None and b != 0.0:
            spd_tf = a / b
        row["spd_tf"] = fmt(spd_tf)

        # spd_all: td(baseline/baseline) / td(kessler_tf/icf) within same benchmark+params
        spd_all: Optional[float] = None
        m_all = idx_all.get(key_b_params(row), {})
        a = m_all.get((args.variant_baseline, args.toolchain_baseline))
        b = m_all.get((args.variant_kessler, args.toolchain_icf))
        if a is not None and b is not None and b != 0.0:
            spd_all = a / b
        row["spd_all"] = fmt(spd_all)

    write_rows(out_path, out_fieldnames, rows)
    print(f"[OK] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())