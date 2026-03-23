# LLM code generation benchmark

Automated pipeline that asks **Claude** (Anthropic) to implement Python `Solution` classes for competitive-programming-style tasks, then **validates** them against the dataset tests, **benchmarks** runtime against canonical solutions, and **accepts or rejects** each submission using configurable rules.

---

## What this project contains

| Item | Purpose |
|------|---------|
| `pipeline.py` | Main entry: load dataset → prompt LLM → extract code → run tests → benchmark → write results |
| `task_dataset.json` | Task definitions (description, canonical solution, `test_case`, generators, optional `small_test_cases`) — expected next to the project or passed via `--dataset` |
| `test_edge_cases.py` | Optional suite that stress-tests the pipeline (real API calls + controlled failures); writes under `output_edgecases/` |
| `PROMPTS.md` | How prompts are constructed (signatures-only interface, retries, extraction alignment) |
| `REPORT.md` | Design notes, acceptance rules, outputs, sample results |

---

## Requirements

- **Python 3.10+** (uses `list[dict]` style type hints)
- **Anthropic API key** with access to the chosen Claude model
- Network access for API calls

---

## Installation

From this directory (`llm-benchmark_task`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Install **`anthropic`** into the venv (not the system Python). If `pip` seems to touch `/Library/Frameworks/...`, deactivate other envs and use `python3 -m pip` as above.

---

## Configuration

Create a **`.env`** file in `llm-benchmark_task/` (same folder as `pipeline.py`). The pipeline loads it at import time. You can start from **`.env.example`**: `cp .env.example .env` then edit.

Example (adjust values):

```env
ANTHROPIC_API_KEY=sk-ant-api03-...
MODEL=claude-sonnet-4-5
MAX_RETRIES=3
BENCHMARK_RUNS=20
PERF_THRESHOLD=2.0
```

| Variable | Required | Default | Meaning |
|----------|----------|---------|---------|
| `ANTHROPIC_API_KEY` | **Yes** | — | Anthropic API secret |
| `MODEL` | No | `claude-sonnet-4-5` | Model ID passed to the Messages API |
| `MAX_RETRIES` | No | `3` | Max generation attempts per task (after failures / bad extraction) |
| `BENCHMARK_RUNS` | No | `20` | `timeit` repetitions per timed solution (mean ms reported) |
| `PERF_THRESHOLD` | No | `2.0` | LLM mean time must be ≤ this multiple of canonical mean to **accept** |

You can also export variables in the shell instead of `.env`.

---

## Running the main pipeline

**Default:** reads `./task_dataset.json` and writes to `./output/`.

```bash
cd /path/to/llm-benchmark_task
source .venv/bin/activate
python3 pipeline.py
```

Explicit paths:

```bash
python3 pipeline.py --dataset ./task_dataset.json --output ./output
python3 pipeline.py --dataset /absolute/path/to/task_dataset.json --output ./my_results
```

**macOS note:** If `python` is not found, use `python3` or `.venv/bin/python`.

### What happens per task

1. Build prompt (canonical **signatures** only, not full reference code — see `PROMPTS.md`).
2. Call the LLM; extract Python from the reply.
3. Run optional `small_test_cases`, then required `test_case`, then `test_case_generator` when present.
4. If correctness passes: benchmark canonical vs LLM on a heaviest-looking call from `test_case`.
5. **Accept** if all required tests pass **and** `llm_ms ≤ PERF_THRESHOLD × canonical_ms`.

Console output is trimmed to milestones (prompt, extraction, three test layers, benchmark metrics, accept/reject).

---

## Main outputs

Written under the directory given by `--output` (default `./output/`):

| File | Description |
|------|-------------|
| `benchmark_results.json` | One JSON object per task: timings, `accepted`, `attempts`, `last_error`, benchmark method/args, etc. |
| `optimized_task_N.py` | Generated solution for task index `N` (or a short placeholder if every attempt failed) |

---

## Edge-case test suite

Runs **eight** scenarios against the real API (with patches where needed to simulate extraction failures, invalid key, etc.):

```bash
python3 test_edge_cases.py
```

Produces:

- **`output_edgecases/EDGE_CASES_SUMMARY.json`** — aggregate summary  
- **`output_edgecases/test_<n>_.../`** — one folder per scenario, each with `benchmark_results.json` and `optimized_task_0.py`

Pipeline stdout during these runs is suppressed so the terminal stays readable; open the folders above for details.

The script resolves `task_dataset.json` next to `test_edge_cases.py` first, then one directory up if needed.

---

## Project layout (typical)

```
llm-benchmark_task/
  pipeline.py
  test_edge_cases.py
  requirements.txt
  task_dataset.json          # bundled dataset (or pass --dataset)
  .env                       # your keys (do not commit)
  output/                    # default pipeline output
  output_edgecases/          # edge-case runs
  PROMPTS.md
  REPORT.md
  README.md
```

---

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| `command not found: python` | Use `python3` or `.venv/bin/python` |
| `ANTHROPIC_API_KEY ... not set` | Add key to `.env` in this folder or `export ANTHROPIC_API_KEY=...` |
| `FileNotFoundError: task_dataset.json` | Run from `llm-benchmark_task` with `task_dataset.json` present, or pass `--dataset /full/path/to/task_dataset.json` |
| `pip` installs to system Python | Use `python3 -m pip install -r requirements.txt` **after** `source .venv/bin/activate` |
| Edge tests “only one file” | The aggregate is `EDGE_CASES_SUMMARY.json`; each scenario also has its own subfolder with `benchmark_results.json` and `optimized_task_0.py` |

---

## Documentation

- **[PROMPTS.md](./PROMPTS.md)** — Prompt structure, API parameters, retries, what is excluded from prompts  
- **[REPORT.md](./REPORT.md)** — Workflow table, components, correctness layers, performance rule, configuration  

---

## License / assignment

This repository is set up for a coursework-style LLM benchmarking assignment. Keep API keys out of version control (`.gitignore` should list `.env` if you use git).
