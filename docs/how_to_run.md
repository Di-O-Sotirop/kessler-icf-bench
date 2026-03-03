From the repository root:

```bash
python3 -m scripts.run.run_suite \
  --defaults configs/defaults.yaml \
  --suite configs/suite.yaml \
  --out results/csv/suite.csv
```
# validate raw suite CSV (lenient: blanks allowed for non-applicable metrics)
python3 scripts/post/validate.py --in results/csv/suite.csv

# strict mode (requires td_<med/mean> present per row)
python3 scripts/post/validate.py --in results/csv/suite.csv --strict

# validate derived CSV (checks speedup ranges too)
python3 scripts/post/validate.py --in results/csv/suite_derived.csv --expect-derived

# optional heuristic monotonicity check
python3 scripts/post/validate.py --in results/csv/suite.csv --monotonic-td