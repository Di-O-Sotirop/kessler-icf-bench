# How to Run the Benchmark Suite

This repository provides a configurable OpenMP offloading benchmark framework for evaluating:

* **Toolchains** (e.g., baseline LLVM vs ICF LLVM)
* **Source variants** (baseline vs Kessler transfer-fused source)
* Parameter grids (bytes, buffers, graphs, etc.)
* Multiple runs with statistical reduction
* Automatic CSV generation
* Optional derived speedup analysis

---

## 1. Prerequisites

Ensure the following are available:

* Python 3.9+
* OpenMP-capable Clang toolchains (baseline and ICF builds)
* CUDA toolkit (if targeting NVIDIA GPUs)
* Working OpenMP offload runtime
* YAML configuration files in `configs/`

---

## 2. Core Execution Workflow

The suite is executed in **two stages**:

1. Run benchmarks → generate raw CSV
2. Post-process → derive compact speedup CSV

---

## 3. Run the Benchmark Suite

From the repository root:

```bash
python3 -m scripts.run.run_suite \
  --defaults configs/defaults.yaml \
  --suite configs/suite.yaml \
  --out results/csv/suite.csv
```

### What this does

For each:

* Benchmark
* Toolchain (`baseline`, `icf`)
* Variant (`baseline`, `kessler_tf`)
* Parameter combination

The suite will:

1. Build the benchmark (once per toolchain + variant)
2. Execute it multiple times
3. Parse `TIME key=value` output
4. Reduce results (median or mean)
5. Optionally compute standard deviation
6. Write one row per configuration to:

```
results/csv/suite.csv
```

---

## 4. Generate Derived Speedups

After the raw suite completes:

```bash
python3 scripts/post/derive.py \
  --in  results/csv/suite.csv \
  --out results/csv/suite_derived.csv
```

This produces:

* Kernel aggregates (if needed)
* Toolchain speedups (ICF vs baseline)
* Source transformation speedups (Kessler vs baseline)
* Combined speedups

Output:

```
results/csv/suite_derived.csv
```

---

## 5. Configuration Files

### `configs/defaults.yaml`

Defines global defaults such as:

* `runs`
* `timeout_s`
* `include_std`
* reducer (`median` or `mean`)
* kernel output cap policy

Example:

```yaml
defaults:
  runs: 21
  timeout_s: 30
  include_std: true
  reducer: median
```

---

### `configs/suite.yaml`

Defines:

* Toolchains
* Variants
* Benchmarks
* Parameter grids
* Metrics to collect

Example:

```yaml
toolchains:
  - baseline
  - icf

variants:
  - baseline
  - kessler_tf

benchmarks:
  graphgen:
    path: benchmarks/synthetic/graphgen
    build_script: build.sh
    run_script: run.sh
    runs: 11
    metrics: ["auto"]
    params:
      bytes: [1024]
      num_buf: [16, 64, 256]
      graph:
        - graphs/chain_k2.json
        - graphs/chain_k8.json
```

---

## 6. Expected Benchmark Output Contract

Each benchmark executable must print timing lines in strict format:

```
TIME <key>=<float>
```

Example:

```
TIME enter=0.000083359
TIME k0=0.000040988
TIME exit=0.000046903
TIME td=0.000255901
```

Valid keys include:

* `enter`
* `exit`
* `td`
* `k0`, `k1`, ..., `kN`
* `kern` (optional aggregate)

The suite parses only these lines.

---

## 7. Output CSV Structure

Each row corresponds to a single configuration:

Columns include:

* `benchmark`
* `variant`
* `toolchain`
* `runs`
* `reducer`
* parameter columns (bytes, num_buf, graph, etc.)
* `<metric>_med` or `<metric>_mean`
* optional `<metric>_std`

---

## 8. Minimal Usage Summary

Run full experiment:

```bash
python3 -m scripts.run.run_suite \
  --defaults configs/defaults.yaml \
  --suite configs/suite.yaml \
  --out results/csv/suite.csv
```

Generate speedups:

```bash
python3 scripts/post/derive.py \
  --in  results/csv/suite.csv \
  --out results/csv/suite_derived.csv
```

That is the complete standard workflow.
