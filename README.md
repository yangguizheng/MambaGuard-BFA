# MambaGuard-BFA

Research code for protecting Mamba language models against weight bit-flip
attacks through Contractive Tied Decomposition, orthogonal rotations,
group-bound sanitization, and selective protection of recurrent parameters
and transformation constants.

Authors: Guizheng Yang, Chengdong Luo, Kejiu Tan, and Jingsong Zhou.
Affiliation: Hechi University. License: MIT.

## Contents

| File | Purpose |
| --- | --- |
| `mambaguard/core.py` | Model transforms, Triton sanitizers, storage accounting, and simulated integer layers |
| `scripts/run_benchmark_suite.py` | Adaptive float and integer attacks, ablations, random faults, and runtime benchmarks |
| `scripts/run_mamba2_nomixfold.py` | Final Mamba-2 configurations with unfolded internal normalization |
| `scripts/run_extended_evaluations.py` | GPU correctness, environment manifest, fair random protection, rotation seeds, latency, and integer replay |
| `scripts/run_numerical_attribution.py` | Batch-size, precision, and cached-decode comparisons |
| `scripts/summarize_tables.py` | Eight Markdown summary tables from experimental logs |
| `scripts/generate_figures.py` | Eight publication figures in PDF and PNG |
| `scripts/reproduce_all.sh` | Complete experiment and reporting sequence |
| `tests/test_cpu_smoke.py` | CPU checks without model downloads |

## Environment and installation

The recorded experiment environment used Linux, Python **3.11.15**, PyTorch
**2.7.1+cu126**, CUDA **12.6**, Triton **3.3.1**, Mamba-SSM **2.2.4**,
Transformers **4.49.0**, and an NVIDIA GeForce RTX 4090 with 24 GB memory.
The GPU experiment scripts require CUDA and the Mamba CUDA extensions.

Create a Python 3.11 environment and run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'setuptools>=68' wheel packaging ninja
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-deps -e .
```

Building CUDA extensions requires a compatible CUDA toolkit and C++ compiler.
The primary experiment packages are pinned to recorded versions. Supporting
package versions were not recorded, so their ranges in `requirements.txt`
are installation constraints, not an exact environment lock.

For CPU checks alone, Python 3.9 or later with NumPy and PyTorch is sufficient:

```bash
python3 -m pip install numpy torch
python3 tests/test_cpu_smoke.py
```

The tests cover contractive embedding and head equivalence with shared weights,
Hadamard orthogonality, structured rotation orientation, linear equivalence,
and group bounds including partial groups, nonfinite values, and sign flips.
Direct script execution adds the repository root to the import path;
`PYTHONPATH=.` and editable installation are also supported.

## Checkpoints and datasets

Supply checkpoint and dataset files separately. They are not bundled or
downloaded by the experiment runners. Keep dataset row order and tokenizer
files fixed when comparing runs.

```text
models/
  mamba-130m/       config.json, pytorch_model.bin
  mamba-370m/       config.json, pytorch_model.bin
  mamba2-130m/      config.json, pytorch_model.bin
  mamba2-370m/      config.json, pytorch_model.bin
  mamba2-1.3b/      config.json, pytorch_model.bin
  gpt-neox-20b-tok/ tokenizer files
  smollm2-135m/     Transformers checkpoint and tokenizer files
  gpt2/            Transformers checkpoint and tokenizer files
data/
  wikitext2_validation.parquet
  wikitext2_test.parquet
  lambada_test.jsonl
  arc_easy_test.parquet
```

Use the corresponding public Mamba and Mamba-2 language-model checkpoints,
the GPT-NeoX-20B tokenizer for Mamba, SmolLM2-135M, and GPT-2. Model loading
retains the experiment's non-strict state loading and explicitly ties Mamba
embedding and output weights. The extended manifest records missing and
unexpected checkpoint keys and checkpoint checksum prefixes for inspection.

WikiText-2 Parquet files must contain a `text` column. Calibration uses the
first eight 256-token validation chunks by default; evaluation uses the first
64 test chunks. LAMBADA JSONL records must contain `text`; the first 500 eligible
examples are scored by exact agreement on every token of the final word using
teacher-forced predictions. ARC-Easy requires `question`, `choices` (with
`label` and `text` lists), and `answerKey`; the first 200 eligible rows are used.
ARC-Easy is optional in the loader but required to reproduce the full tables.

## Reproduction

Inspect the full command sequence, then run it:

```bash
bash scripts/reproduce_all.sh --dry-run
bash scripts/reproduce_all.sh --model-root ./models --data-dir ./data \
  --runs-dir ./results --output-dir ./figures
```

The runner executes jobs sequentially and sets CPU math-library thread counts
to one. It includes float attacks, calibration offsets, both precisions,
integer attacks, random faults, ablations, stronger attack searches, rotation
seeds, correctness checks, latency measurements, and numerical attribution.
Use `--stage smoke`, `--stage experiments`, or `--stage reports` to run a subset.
Existing output files with the same names are overwritten.

Individual entry points accept `--help`. Examples:

```bash
python3 scripts/run_benchmark_suite.py --model mamba-130m --dtype bf16 \
  --num-bits 50 --run-ablations --run-int8 --run-seu --run-saturation
python3 scripts/run_mamba2_nomixfold.py --runs-dir ./results
python3 scripts/run_extended_evaluations.py --sections manifest latency robustness int8
python3 scripts/run_numerical_attribution.py
python3 scripts/summarize_tables.py --runs-dir ./results --output ./results/tables.md
python3 scripts/generate_figures.py --runs-dir ./results --output-dir ./figures
```

All paths are relative to the caller's working directory unless absolute paths
are supplied. Benchmark logs are written under `results/benchmark/`; extended
checks and attribution logs are under `results/extended/`. Tables and figures
consume this layout directly. The table output accepts `--output -` for stdout.
Run all experiment stages before producing the complete tables and figures.

## Experimental interpretation

- Contractive Tied Decomposition uses `s_f = max(abs(gamma_f), 1)`, preserves
  shared floating-point embedding and head weights, and bounds both inverse
  embedding scales and head scales in magnitude by one.
- Final Mamba-2 results keep `mixer.norm` unfolded and include it in the
  protected parameter domain. The benchmark suite also runs the folded
  configuration for comparison; final Mamba-2 tables use the separate unfolded
  runs. Block-Hadamard uses block size 128 and group bounds use group size 64.
- The guard zeroes nonfinite and out-of-bound exposed weights. It cannot detect
  every bit flip, including same-magnitude sign changes. Protected parameters,
  constants, and bounds are accounted for explicitly. Protection is simulated
  with clean copies; SECDED storage is an estimate, not a hardware implementation.
- Integer evaluation simulates W8A16 with integer weights, stored row scales,
  integer group bounds, and floating-point matrix multiplication. It is not an
  integer inference kernel. Integer conversion can separate the output head
  from the embedding; the accounting reports this storage cost.
- Float attacks retain their candidate search, verification budgets, and
  numerical-divergence stopping rule. Accuracy thresholds are first observed
  crossings on the evaluation schedule, rather than continuously observed
  crossing times. Random hardware faults retain 100 trials per setting and
  Wilson confidence intervals.
- Latency retains CUDA synchronization, warmup, per-step checks, fixed-step
  intervals approximating 64 ms, and cached decoding. Numerical results can
  depend on precision, batching, and execution paths. The architecture figure
  includes reported numerical annotations; its text is not recalculated from
  new runs. Other plots read their measurements from the JSON logs.

## Citation and archival

Use `CITATION.cff` for the software citation and `LICENSE` for redistribution
terms. Before publishing a GitHub release and archiving it on Zenodo, set the
release version consistently in the package metadata and citation file. Add
the assigned repository URL, release date, and Zenodo DOI after they exist.
Checkpoints, datasets, caches, and generated results are excluded from source
control by default. Archive selected result logs separately when publishing
experimental evidence, together with the generated environment and checksum
manifest.
