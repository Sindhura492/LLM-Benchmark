# Prompt engineering strategy

This document describes how `pipeline.py` builds prompts for Claude. The goal is reliable, testable Python code—not prose—and an interface that matches the dataset without leaking the full canonical implementation.

## Model and API settings

| Setting | Value | Rationale |
|--------|--------|-----------|
| Model | `MODEL` env (default `claude-sonnet-4-5`) | Strong coding quality; configurable per run |
| `temperature` | `0` | Reduces randomness so runs are more repeatable |
| `max_tokens` | `4096` | Enough room for a full `Solution` class with imports |

## Initial prompt (`build_prompt`)

Structure:

1. **Role** — Expert competitive programmer; implement an optimized Python solution.
2. **Problem** — Full `markdown_description` from the dataset (unchanged).
3. **Expected interface** — A fenced Python block containing **only** `class Solution` lines and `def` signatures extracted from `canonical_solution` via `_extract_signature()`. A placeholder comment marks where implementation goes.
   - **Why signatures only:** The assignment treats the canonical solution as a performance baseline. Showing the full reference code would let the model copy it; exposing only signatures forces an independent algorithm while keeping names and types correct.
4. **Requirements** — Class name `Solution`, exact method names/types, explicit imports (`typing`, `math`, etc.), aim for good complexity.
5. **Hint from tests** — The first line of `test_case` is quoted so the model sees the assert style (e.g. how `solution` is invoked).
6. **Output contract** — Return **only** one fenced `python` block; no explanation outside the block. This matches what `extract_code()` parses first.

## Retry prompt (`build_retry_prompt`)

On failure (extraction error, failed `small_test_cases`, or failed primary `test_case`), the same base prompt is reused and a **Fix required** section is appended with:

- Attempt number
- The previous error string (`last_error`) from the pipeline

The model is asked to return a **corrected full solution** in a single `python` fenced block. This gives deterministic self-correction without manual edits.

## Code extraction expectations

Prompts are aligned with `extract_code()`:

1. Prefer ` ```python ... ``` `
2. Else any fenced block
3. Else fallback regex from `class Solution` / imports

If the model ignores the format, extraction fails and the error feeds into the next retry.

## What is *not* in the prompt

- Full canonical implementation (by design)
- Modified `test_case` assertions (dataset rules: do not alter official tests)
- Performance targets in natural language (accept/reject uses measured times vs `PERF_THRESHOLD` in code, not the prompt)

## Summary

Prompts are **structured, minimal, and test-aligned**: problem statement + signatures + strict output format + optional retry with concrete errors. That keeps the pipeline predictable and the benchmark meaningful relative to the canonical baseline.
