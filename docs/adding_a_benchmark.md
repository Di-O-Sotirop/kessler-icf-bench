# Integrating a New Benchmark into the Suite

This section explains the exact requirements and steps needed to integrate a new benchmark into the framework.

The goal is to make the benchmark compatible with:

* Toolchain switching (baseline vs ICF)
* Source variant switching (baseline vs kessler_tf)
* Parameter grid execution
* Multi-run statistical reduction
* Automatic CSV reporting

---

# 1. Required Directory Structure

Create a new benchmark directory:

```
benchmarks/<category>/<benchmark_name>/
```

Example:

```
benchmarks/synthetic/vadd_td/
```

Inside this directory you must provide:

```
build.sh        (optional but recommended)
run.sh          (required)
src/            (source files)
```

---

# 2. Benchmark Source Requirements

Your benchmark executable must:

### A) Print strict timing lines

The suite parses only lines of the form:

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

If the suite expects keys that are not printed, execution fails.

---

### B) Include warmup inside the source

Warmup must happen in the benchmark itself (not in the runner).
Example:

```cpp
int x = 1;
#pragma omp target map(tofrom:x)
{ x += 1; }
```

---

### C) Match the metric contract

Your benchmark must print the metrics declared in `suite.yaml`.

Typical patterns:

| Pattern                              | Required Keys               |
| ------------------------------------ | --------------------------- |
| Single `target`                      | `k0`, `td`                  |
| `enter data` + kernels + `exit data` | `enter`, `k*`, `exit`, `td` |
| Aggregate only                       | `kern`, `td`                |

---

# 3. Variant Model (Very Important)

The suite assumes:

```
variant ∈ { baseline, kessler_tf }
```

Meaning:

* `baseline` → original OpenMP source
* `kessler_tf` → manually transfer-fused source version

These are separate source files.

Example:

```
src/baseline.cpp
src/kessler_tf.cpp
```

Do NOT introduce additional variant names.

---

# 4. Toolchain Model

The suite assumes:

```
toolchain ∈ { baseline, icf }
```

Meaning:

* `baseline` → standard LLVM/OpenMP
* `icf` → ICF-modified LLVM/OpenMP

Toolchain selection must happen inside `build.sh`.

---

# 5. build.sh Contract

`build.sh` is called once per:

```
(benchmark, toolchain, variant)
```

The environment provides:

* `TOOLCHAIN`
* `VARIANT`

Your script must:

1. Select the correct compiler path
2. Select the correct source file
3. Produce a deterministic executable

Example pattern:

```bash
if [ "$TOOLCHAIN" = "baseline" ]; then
  CLANG=/path/to/baseline/clang++
else
  CLANG=/path/to/icf/clang++
fi

if [ "$VARIANT" = "baseline" ]; then
  SRC=src/baseline.cpp
else
  SRC=src/kessler_tf.cpp
fi

$CLANG -O3 -fopenmp -fopenmp-targets=nvptx64 \
  $SRC -o bin/${VARIANT}_${TOOLCHAIN}.out
```

---

# 6. run.sh Contract

`run.sh` is called for every parameter combination and repetition.

Environment variables provided:

* `TOOLCHAIN`
* `VARIANT`
* `RUN_INDEX`
* `PARAM_<name>` (for each param)
* `METRICS` (comma-separated list of expected keys)

Your script must:

1. Select the correct executable
2. Pass parameters to the program
3. Exit nonzero on failure

Example:

```bash
EXE=bin/${VARIANT}_${TOOLCHAIN}.out

$EXE \
  --bytes $PARAM_BYTES \
  --num-buf $PARAM_NUM_BUF
```

---

# 7. Add Benchmark to suite.yaml

Add an entry:

```yaml
benchmarks:
  vadd_td:
    path: benchmarks/synthetic/vadd_td
    build_script: build.sh
    run_script: run.sh
    runs: 21
    metrics: ["enter", "k0", "exit", "td"]
    params:
      bytes: [1024, 4096, 16384]
      num_buf: [16, 64]
```

If the benchmark generates dynamic numbers of kernels (like graphgen):

```yaml
metrics: ["auto"]
```

---

# 8. Parameter Expansion

The suite expands the Cartesian product of:

```
bytes × num_buf × graph × ...
```

Each combination becomes one CSV row per:

```
(toolchain, variant)
```

---

# 9. Kernel Output Guard (Optional)

If the benchmark can generate many kernels (e.g., k0..k127),
the suite supports a configurable cap.

Example default:

```yaml
defaults:
  max_kernels: 5
  kernel_policy: first   # or total_only
```

This prevents CSV explosion.

---

# 10. Final Validation Checklist

Before running the full suite, verify:

* [ ] `build.sh` builds both toolchains
* [ ] Both variants compile
* [ ] `run.sh` executes correctly
* [ ] Benchmark prints strict `TIME key=value`
* [ ] Keys match `metrics:` in suite.yaml
* [ ] Warmup is inside source
* [ ] Exit code is nonzero on failure

---

# 11. Full Workflow After Integration

Run full experiment:

```bash
python3 -m scripts.run.run_suite \
  --defaults configs/defaults.yaml \
  --suite configs/suite.yaml \
  --out results/csv/suite.csv
```

Then derive speedups:

```bash
python3 scripts/post/derive.py \
  --in  results/csv/suite.csv \
  --out results/csv/suite_derived.csv
```

If both succeed without missing TIME keys,
the benchmark is fully integrated.

---

This defines the complete integration contract for any benchmark added to the suite.
