#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def die(msg: str, code: int = 2) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


def is_bad_float(x: str) -> bool:
    """Empty, NaN, Inf, or non-float."""
    if x is None:
        return True
    s = str(x).strip()
    if s == "":
        return True
    try:
        v = float(s)
    except ValueError:
        return True
    return (not math.isfinite(v))


def parse_float(x: str) -> Optional[float]:
    s = str(x).strip()
    if s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def load_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.exists():
        die(f"input CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            die("CSV has no header")
        rows = list(r)
        return list(r.fieldnames), rows


def find_metric_cols(header: List[str]) -> Tuple[List[str], List[str], str]:
    """
    Detect metric columns of the form:
      <metric>_med or <metric>_mean
    and optional:
      <metric>_std
    Returns (metric_names, metric_value_cols, suffix)
    """
    # Prefer med if present, else mean
    has_med = any(h.endswith("_med") for h in header)
    suffix = "med" if has_med else "mean"
    val_cols = [h for h in header if h.endswith(f"_{suffix}")]

    metric_names: List[str] = []
    for c in val_cols:
        metric_names.append(c[: -(len(suffix) + 1)])  # strip _med/_mean

    # Keep stable order as in header
    seen = set()
    metric_names_ordered = []
    for m in metric_names:
        if m not in seen:
            seen.add(m)
            metric_names_ordered.append(m)

    return metric_names_ordered, val_cols, suffix


def validate_required_columns(header: List[str], required: List[str]) -> None:
    missing = [c for c in required if c not in header]
    if missing:
        die(f"missing required columns: {missing}")


def validate_rows_numeric(
    rows: List[Dict[str, str]],
    numeric_cols: List[str],
    allow_blank_cols: List[str],
    fail_on_blank_numeric: bool,
    min_positive_cols: List[str],
) -> int:
    """
    - numeric_cols: columns we expect to be parseable floats if present
    - allow_blank_cols: allowed to be blank (e.g., metrics not emitted for that benchmark)
    - fail_on_blank_numeric: if True, blank numeric in non-allowed columns is error
    - min_positive_cols: if present and non-blank, must be > 0 (e.g. timings)
    Returns number of errors found.
    """
    errors = 0
    for i, row in enumerate(rows):
        for c in numeric_cols:
            s = row.get(c, "")
            if str(s).strip() == "":
                if fail_on_blank_numeric and (c not in allow_blank_cols):
                    errors += 1
                    warn(f"row {i}: blank numeric in column '{c}' (not allowed)")
                continue

            v = parse_float(s)
            if v is None:
                errors += 1
                warn(f"row {i}: non-float/NaN/Inf in column '{c}': {s!r}")
                continue

            if c in min_positive_cols and v <= 0.0:
                errors += 1
                warn(f"row {i}: non-positive value in '{c}': {v}")
    return errors


def validate_speedups(
    header: List[str],
    rows: List[Dict[str, str]],
    min_ok: float,
    max_ok: float,
) -> int:
    """
    Validate any column that looks like a speedup:
      - suffix "_sp" or "speedup" in name (case-insensitive)
    If present and numeric, must be within [min_ok, max_ok].
    """
    sp_cols = []
    for h in header:
        hl = h.lower()
        if hl.endswith("_sp") or "speedup" in hl:
            sp_cols.append(h)

    if not sp_cols:
        return 0

    errors = 0
    for i, row in enumerate(rows):
        for c in sp_cols:
            s = row.get(c, "")
            if str(s).strip() == "":
                continue
            v = parse_float(s)
            if v is None:
                errors += 1
                warn(f"row {i}: invalid speedup in '{c}': {s!r}")
                continue
            if v < min_ok or v > max_ok:
                errors += 1
                warn(f"row {i}: speedup out of range in '{c}': {v} (range {min_ok}..{max_ok})")
    return errors


def validate_monotonic_td(
    header: List[str],
    rows: List[Dict[str, str]],
    td_col: str,
    bytes_col: str,
    group_cols: List[str],
) -> int:
    """
    Optional check: within each group (benchmark/variant/toolchain/other params except bytes),
    td should be non-decreasing with bytes.
    This is a heuristic; we treat violations as WARN by default (but count as errors here).
    """
    if td_col not in header or bytes_col not in header:
        return 0

    # group key = tuple of (col,value) excluding bytes
    buckets: Dict[Tuple[str, ...], List[Tuple[int, int, float]]] = defaultdict(list)
    for i, row in enumerate(rows):
        b = row.get(bytes_col, "").strip()
        td = row.get(td_col, "").strip()
        if b == "" or td == "":
            continue
        try:
            b_i = int(float(b))
        except ValueError:
            continue
        td_f = parse_float(td)
        if td_f is None:
            continue

        key_parts: List[str] = []
        for c in group_cols:
            key_parts.append(row.get(c, ""))
        key = tuple(key_parts)
        buckets[key].append((i, b_i, td_f))

    errors = 0
    for key, pts in buckets.items():
        pts.sort(key=lambda x: x[1])  # by bytes
        last_b = None
        last_td = None
        for (row_i, b_i, td_f) in pts:
            if last_b is not None and b_i >= last_b:
                if td_f + 1e-12 < (last_td or 0.0):  # allow tiny epsilon
                    errors += 1
                    warn(
                        f"monotonic violation: bytes {last_b}->{b_i} but {td_col} {last_td}->{td_f} "
                        f"(row {row_i}) group={key}"
                    )
            last_b = b_i
            last_td = td_f
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate suite CSV for missing/invalid values.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV (suite.csv or derived).")
    ap.add_argument("--strict", action="store_true", help="Fail on blank numeric values (except allowed blanks).")
    ap.add_argument("--expect-derived", action="store_true", help="Expect derived speedup columns (validate ranges).")
    ap.add_argument("--min-speedup", type=float, default=0.01, help="Minimum allowed speedup (if present).")
    ap.add_argument("--max-speedup", type=float, default=1000.0, help="Maximum allowed speedup (if present).")
    ap.add_argument("--monotonic-td", action="store_true", help="Heuristic: td should not decrease as bytes increases.")
    args = ap.parse_args()

    path = Path(args.inp)
    header, rows = load_csv(path)
    if not rows:
        die("CSV has header but no data rows")

    # Base columns (must exist for suite.csv; derived may have more).
    base_required = ["benchmark", "variant", "toolchain", "runs", "reducer"]
    validate_required_columns(header, base_required)

    # Identify metric columns
    metric_names, metric_val_cols, suffix = find_metric_cols(header)

    # Timing columns we consider "must be > 0 if present"
    # Rule: any metric value column that is present and non-blank must be > 0.
    # (You can relax later for synthetic 0 kernels; but your suite prints times, so this is fine.)
    min_positive_cols = list(metric_val_cols)

    # std cols: optional; if present and non-blank must be >= 0
    std_cols = [h for h in header if h.endswith("_std")]
    # we will check std_cols numeric; non-negative constraint is handled below
    numeric_cols = list(metric_val_cols) + list(std_cols)

    # Allow blanks for metrics that are not applicable for a given row (common due to union schema)
    allow_blank = numeric_cols[:]  # all metric/std cells can be blank in rows where not applicable

    # But if strict, require that for each row, at least td_<suffix> exists (non-blank)
    td_col = f"td_{suffix}"
    if td_col not in header:
        warn(f"no '{td_col}' column found; td checks will be skipped")
    else:
        # In strict mode we demand td present for each row
        if args.strict:
            allow_blank = [c for c in allow_blank if c != td_col]

    # Validate numeric parse + positivity
    errors = 0
    errors += validate_rows_numeric(
        rows=rows,
        numeric_cols=numeric_cols,
        allow_blank_cols=allow_blank,
        fail_on_blank_numeric=args.strict,
        min_positive_cols=min_positive_cols,
    )

    # std >= 0
    for i, row in enumerate(rows):
        for c in std_cols:
            s = row.get(c, "").strip()
            if s == "":
                continue
            v = parse_float(s)
            if v is None:
                continue
            if v < 0.0:
                errors += 1
                warn(f"row {i}: negative std in '{c}': {v}")

    # Derived speedups (if present)
    if args.expect_derived:
        errors += validate_speedups(
            header=header,
            rows=rows,
            min_ok=args.min_speedup,
            max_ok=args.max_speedup,
        )

    # Optional monotonicity check
    if args.monotonic_td and td_col in header and "bytes" in header:
        # group by all identifiers except bytes; keep it simple and stable
        group_cols = ["benchmark", "variant", "toolchain", "runs", "reducer"]
        # include other params besides bytes if they exist (e.g., num_buf, graph)
        for c in header:
            if c in group_cols or c in ("bytes",) or c.endswith(f"_{suffix}") or c.endswith("_std"):
                continue
            # keep only param-like columns (heuristic: short names you use)
            # safe approach: include everything non-metric as a group col
            if c not in group_cols:
                group_cols.append(c)

        errors += validate_monotonic_td(
            header=header,
            rows=rows,
            td_col=td_col,
            bytes_col="bytes",
            group_cols=group_cols,
        )

    if errors:
        die(f"validation failed: {errors} issue(s) detected")
    print(f"[OK] validation passed: {path} ({len(rows)} rows, {len(header)} cols, metrics={metric_names})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())