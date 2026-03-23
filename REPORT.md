# Pipeline report

This report summarises the end-to-end behaviour of `pipeline.py`, the acceptance criteria, principal implementation choices, and a sample outcome from `output/benchmark_results.json`.

## Workflow (per task)

| Step | Action |
|------|--------|
| 1. Load | Read `task_dataset.json`; validate required fields |
| 2. Prompt | Build prompt; call Anthropic API (with retries on failure) |
| 3. Extract | Parse response with `extract_code()` |
| 4. Validate | Run `small_test_cases` (if present), `test_case`, then `test_case_generator` when available |
| 5. Benchmark | Only if correctness passes: time canonical and LLM solutions with `timeit` |
| 6. Decide | Set `accepted` from correctness + performance rule |

Benchmarking does **not** run unless the primary `test_case` suite succeeds, so timings are never attributed to known-broken code.

## Main components

| Component | Function |
|-----------|----------|
| `_load_dotenv()` | Loads `.env` before module-level config reads `MODEL`, `MAX_RETRIES`, etc. |
| `_exec_globals()` | Supplies `exec()` with typing aliases, `inf`, `defaultdict`, and `__name__` so snippets match a judge-like environment and generator `__main__` blocks do not run |
| `_extract_signature()` | Reduces canonical code to class/method lines for the prompt only |
| `extract_code()` | Regex-based extraction: python-tagged fence → generic fence → `Solution`/import fallback |
| `extract_benchmark_target()` | AST walk over `test_case`; selects a “heavy” `solution.method(...)` call for timing |
| `performance_acceptable()` | Returns true when `llm_ms <= canonical_ms * PERF_THRESHOLD` |

## Correctness layers

| Layer | Dataset field | Behaviour |
|-------|---------------|-----------|
| Optional smoke | `small_test_cases` | Skipped if empty; failure triggers retry |
| Primary | `test_case` | Required; official assertion suite |
| Dynamic | `test_case_generator` | Generator is `exec`’d; `test_generated_test_cases(n)` supplies asserts; stdout suppressed during generator execution |

## Performance measurement

| Aspect | Detail |
|--------|--------|
| Target | One `(method_name, args)` pair derived from `test_case` (heuristic by argument “weight”: string length, list length, scaled integers) |
| Procedure | Same arguments for canonical and LLM code; `Solution` instantiated after `exec` |
| Metric | Mean ms per call: `(timeit total seconds / BENCHMARK_RUNS) * 1000` |
| Acceptance | All required tests pass **and** LLM mean ≤ `PERF_THRESHOLD` × canonical mean (default `2.0`) |

Rejection for failed tests or excessive runtime is expected behaviour when reported correctly; it does not indicate a faulty pipeline.

## Output artifacts

| Path | Contents |
|------|----------|
| `output/optimized_task_N.py` | Latest generated solution per task index, or a placeholder if all attempts failed |
| `output/benchmark_results.json` | Per-task record: timings, `accepted`, `attempts`, `last_error`, benchmark method and args, etc. |

Console output per task is limited to milestones (prompt, extraction, three test layers, benchmark metrics, accept/reject).

## Sample run (reference `benchmark_results.json`)

The table below reflects one successful full run on the five bundled tasks (`PERF_THRESHOLD=2.0`, `BENCHMARK_RUNS=20`). Absolute millisecond values vary by hardware and run.

| Task | Accepted | Attempts | Note |
|------|----------|------------|------|
| Longest Substring Without Repeating Characters | Yes | 1 | — |
| Median of Two Sorted Arrays | Yes | 2 | First attempt failed `small_test_cases`; second succeeded |
| Regular Expression Matching | Yes | 1 | — |
| Container With Most Water | Yes | 1 | — |
| Generate Parentheses | Yes | 1 | — |

## Edge-case testing

| Script | Purpose |
|--------|---------|
| `test_edge_cases.py` | Exercises API errors, extraction failures, tight performance threshold, missing optional fields, retry paths |

Outputs are written under `output_edgecases/<scenario>/` with an aggregate `EDGE_CASES_SUMMARY.json`.

## Configuration

| Variable | Required | Default | Role |
|----------|----------|---------|------|
| `ANTHROPIC_API_KEY` | Yes | — | API authentication |
| `MODEL` | No | `claude-sonnet-4-5` | Claude model id |
| `MAX_RETRIES` | No | `3` | Max generation attempts per task |
| `BENCHMARK_RUNS` | No | `20` | `timeit` repetitions per solution |
| `PERF_THRESHOLD` | No | `2.0` | Allowed slowdown vs canonical (multiplier) |

## Limitations

| Topic | Limitation |
|-------|------------|
| Timing | Microbenchmark-level; small ratios may reflect noise |
| Generators | Dynamic tests assume `test_generated_test_cases` as in the provided dataset |
| Execution model | `exec()` matches typical local judges; not a hardened sandbox |

Further setup is documented in `README.md`. Prompt design is documented in `PROMPTS.md`.
