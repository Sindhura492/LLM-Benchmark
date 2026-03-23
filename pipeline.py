"""
Automated LLM-Based Code Generation Benchmark

Uses Claude Sonnet to generate optimized Python solutions, validates correctness,
and benchmarks performance against canonical implementations.

Required workflow (per the assignment):
    1. Load     →  Read dataset, extract fields
    2. Prompt   →  Build prompt, call LLM
    3. Extract  →  Parse response, pull out Python code
    4. Validate →  Instantiate Solution, run test assertions
    5. Benchmark → Time both canonical and LLM solutions
    6. Decide   →  Accept/reject, store results
"""

import argparse
import ast
import contextlib
import io
import json
import os
import re
import sys
import timeit
import typing
from math import inf
from pathlib import Path
from typing import Any

import anthropic



def _load_dotenv(path: str = ".env") -> None:
    """Read key=value pairs from a .env file into os.environ (if the file exists)."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)

_load_dotenv()



MODEL          = os.getenv("MODEL", "claude-sonnet-4-5")
MAX_RETRIES    = int(os.getenv("MAX_RETRIES", "3"))
BENCHMARK_RUNS = int(os.getenv("BENCHMARK_RUNS", "20"))
PERF_THRESHOLD = float(os.getenv("PERF_THRESHOLD", "2.0"))



# Helpers



def _exec_globals() -> dict[str, Any]:
    """
    Seed the exec() namespace with names the dataset snippets expect
    (List, inf, etc.) — mirrors LeetCode's implicit environment.
    """
    return {
        "__builtins__": __builtins__,
        "__name__": "__exec__",
        "List": typing.List,
        "Dict": typing.Dict,
        "Tuple": typing.Tuple,
        "Set": typing.Set,
        "Optional": typing.Optional,
        "DefaultDict": __import__("collections").defaultdict,
        "inf": inf,
    }


# Step 1 — Load
# Read the dataset JSON file and extract markdown_description

def load_dataset(path: str) -> list[dict]:
    """Parse the task JSON and validate that every entry has the required fields."""
    dataset_path = Path(path).expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with open(dataset_path, encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("Dataset must be a non-empty JSON array")

    required_fields = {"markdown_description", "canonical_solution", "test_case"}
    for i, task in enumerate(data):
        missing = required_fields - task.keys()
        if missing:
            raise ValueError(f"Task {i} is missing fields: {missing}")

    return data


# Step 2 — Prompt


def _extract_signature(canonical_code: str) -> str:
    """
    Pull just the class name and method signature(s) from the canonical solution,
    so the LLM knows the expected interface without seeing the implementation.
    """
    lines = canonical_code.strip().splitlines()
    sig_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("class ") or stripped.startswith("def "):
            sig_lines.append(line)
    return "\n".join(sig_lines) if sig_lines else lines[0]


def build_prompt(task: dict) -> str:
    """
    Construct the initial prompt for a task.

    Only exposes the method signature from the canonical solution so the LLM
    must generate its own algorithm rather than copying the reference.
    """
    description     = task["markdown_description"].strip()
    canonical       = task["canonical_solution"].strip()
    signature       = _extract_signature(canonical)
    first_test_line = task["test_case"].strip().split("\n")[0]

    return f"""You are an expert competitive programmer. Your task is to implement an optimized Python solution.

## Problem

{description}

## Expected Interface

The solution must follow this exact class and method signature:

```python
{signature}
    # your implementation here
```

## Your Task

Write a Python `Solution` class that solves the problem above.

Requirements:
1. The class MUST be named `Solution`.
2. The method name and parameter types MUST exactly match the signature above.
3. Include ALL necessary imports at the top (e.g. `from typing import List`, `from math import inf`).
4. Aim for optimal time complexity.
5. The solution will be tested like this: `{first_test_line}`

## Output Format

Return ONLY a single fenced Python code block — no explanation, no prose before or after:

```python
# your solution here
```"""


def build_retry_prompt(task: dict, previous_error: str, attempt_num: int) -> str:
    """
    Re-prompt after a failed attempt — feed the error back so the model
    can self-correct without manual intervention.
    """
    base = build_prompt(task)
    return f"""{base}

## Fix required

Your previous output (attempt {attempt_num}) was rejected:

```
{previous_error}
```

Return a **corrected** full solution in a single `python` fenced code block only."""


def call_llm(prompt: str, client: anthropic.Anthropic) -> str:
    """
    Send the prompt to Claude and return the raw text response.
    Temperature 0 for deterministic, reproducible output.
    """
    message = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# Step 3 — Extract
# Parse the LLM response and extract the Python code implementing the solution.

def extract_code(response_text: str) -> str:
    """
    Three-tier extraction (most specific → most lenient):
    1. Fenced block with 'python' tag
    2. Any fenced block
    3. Raw class definition fallback
    """
    match = re.search(r"```python\s*\n(.*?)```", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*\n(.*?)```", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"((?:^|\n)(?:from|import|class Solution).*)", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    raise ValueError("Could not extract Python code from LLM response")


# Step 4 — Validate
# Instantiate the Solution class and execute all assertions in test_case.
# run small_test_cases and test_case_generator

def _load_solution(llm_code: str) -> Any:
    """exec() the LLM code and return a Solution instance (or raise)."""
    namespace = _exec_globals()
    exec(llm_code, namespace)
    if "Solution" not in namespace:
        raise RuntimeError("No class named 'Solution' in generated code")
    return namespace["Solution"]()


def run_small_test_cases(llm_code: str, small_test_cases: str) -> tuple[bool, str]:
    """
    Run the small_test_cases field — a few basic sanity checks.
    These are optional per the assignment but useful as a quick smoke test
    before the full suite.
    """
    if not small_test_cases.strip():
        return True, "no small_test_cases provided"

    try:
        solution = _load_solution(llm_code)
    except Exception as exc:
        return False, f"Solution load failed: {exc!r}"

    try:
        # small_test_cases often starts with `solution = Solution()`
        # inject our own instance under that name so the asserts work
        exec(small_test_cases, {**_exec_globals(), "solution": solution, "Solution": type(solution)})
    except AssertionError as exc:
        return False, f"Assertion failed: {exc!r}"
    except Exception as exc:
        return False, f"Error: {exc!r}"

    return True, "all small test cases passed"


def validate_solution(llm_code: str, test_case: str) -> tuple[bool, str]:
    """
    Run the main test_case suite (100 pre-generated assertions).
    This is the official correctness gate — binary pass/fail.
    """
    try:
        solution = _load_solution(llm_code)
    except Exception as exc:
        return False, f"{exc!r}"

    try:
        exec(test_case, {"solution": solution})
    except AssertionError as exc:
        return False, f"Assertion failed: {exc!r}"
    except Exception as exc:
        return False, f"Test harness error: {exc!r}"

    return True, "all assertions passed"


def generate_and_run_dynamic_tests(
    llm_code: str, generator_code: str, num_cases: int = 20,
) -> tuple[bool, str, str]:
    """
    Execute the test_case_generator to produce fresh random assertions,
    then run them against the LLM solution.

    Returns (passed, message, generated_assertions_text).

    The generator scripts define `test_generated_test_cases(n)` which
    returns a list of assert strings, or `generate_test_case()` which
    returns (inputs, expected_result) tuples.
    """
    if not generator_code.strip():
        return True, "no test_case_generator provided", ""

    gen_ns = _exec_globals()
    devnull = io.StringIO()
    try:
        with contextlib.redirect_stdout(devnull):
            exec(generator_code, gen_ns)
    except Exception as exc:
        return False, f"Generator exec failed: {exc!r}", ""

    assertions: list[str] = []

    if "test_generated_test_cases" in gen_ns:
        try:
            with contextlib.redirect_stdout(devnull):
                assertions = gen_ns["test_generated_test_cases"](num_cases)
        except Exception as exc:
            return False, f"test_generated_test_cases() raised: {exc!r}", ""
    elif "generate_test_case" in gen_ns:
        return True, "generator only has generate_test_case() — use test_generated_test_cases() instead", ""
    else:
        return True, "generator has no recognized entry point — skipped", ""

    if not assertions:
        return True, "generator produced 0 assertions — skipped", ""

    dynamic_test_code = "\n".join(assertions)

    try:
        solution = _load_solution(llm_code)
    except Exception as exc:
        return False, f"Solution load failed: {exc!r}", dynamic_test_code

    try:
        exec(dynamic_test_code, {"solution": solution})
    except AssertionError as exc:
        return False, f"Dynamic assertion failed: {exc!r}", dynamic_test_code
    except Exception as exc:
        return False, f"Dynamic test error: {exc!r}", dynamic_test_code

    return True, f"all {len(assertions)} dynamic assertions passed", dynamic_test_code



# Step 5 — Benchmark

def _expr_to_value(node: ast.expr) -> Any:
    """Safely evaluate a literal AST node to a Python value."""
    return ast.literal_eval(ast.unparse(node))


def extract_solution_calls(test_case: str) -> list[tuple[str, tuple[Any, ...]]]:
    """
    Walk the test_case AST and collect every solution.method(...) call
    inside an assert — preserving file order.
    """
    tree = ast.parse(test_case)
    out: list[tuple[str, tuple[Any, ...]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        call: ast.expr | None = None
        if isinstance(test, ast.Compare):
            call = test.left
        elif isinstance(test, ast.Call):
            call = test
        if not isinstance(call, ast.Call):
            continue
        fn = call.func
        if (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "solution"
        ):
            args = tuple(_expr_to_value(a) for a in call.args)
            out.append((fn.attr, args))
    return out


def _arg_weight(args: tuple[Any, ...]) -> int:
    """Rough input-size proxy — ensures we benchmark on a non-trivial case."""
    w = 0
    for a in args:
        if isinstance(a, str):
            w += len(a)
        elif isinstance(a, list):
            w += len(a)
        elif isinstance(a, int):
            w += a * 500
    return w


def extract_benchmark_target(test_case: str) -> tuple[str, tuple[Any, ...]]:
    """Pick the heaviest (method_name, args) pair from the test assertions."""
    calls = extract_solution_calls(test_case)
    if not calls:
        raise ValueError("No solution.* calls found in test_case")
    return max(calls, key=lambda c: _arg_weight(c[1]))


def benchmark_mean_ms(code: str, method_name: str, args: tuple[Any, ...]) -> float:
    """
    Mean milliseconds per call, averaged over BENCHMARK_RUNS iterations.
    Matches the assignment's timeit pattern.
    """
    ns = _exec_globals()
    exec(code, ns)
    sol = ns["Solution"]()
    method = getattr(sol, method_name)

    def run_once() -> None:
        method(*args)

    total_sec = timeit.timeit(run_once, number=BENCHMARK_RUNS)
    return (total_sec / BENCHMARK_RUNS) * 1000.0


# Step 6 — Decide

def performance_acceptable(canonical_ms: float, llm_ms: float) -> bool:
    """
    A solution is accepted only if both conditions hold:
      1. All correctness tests pass  (checked before calling this)
      2. Runtime does not regress beyond PERF_THRESHOLD × canonical
    """
    return llm_ms <= canonical_ms * PERF_THRESHOLD


# runs steps 1-6 for every task

def _separator(label: str, char: str = "=", width: int = 70) -> str:
    return f"\n{char * width}\n  {label}\n{char * width}"


def _indent(text: str, prefix: str = "    | ") -> str:
    """Indent every line of *text* with *prefix* for readable nested output."""
    return "\n".join(prefix + line for line in text.splitlines())


def run_pipeline(dataset_path: str, output_dir: str) -> None:
    """
    Execute the full benchmark loop for every task in the dataset.
    Each iteration follows the six required stages in strict order.
    Runs fully unattended — no manual intervention at any point.
    """
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    api_key = os.environ["ANTHROPIC_API_KEY"]
    client = anthropic.Anthropic(api_key=api_key)

    results: list[dict[str, Any]] = []

    print(_separator("PIPELINE START"))
    print(f"  Model: {MODEL}  |  Retries: {MAX_RETRIES}  |  Benchmark runs: {BENCHMARK_RUNS}  |  Threshold: {PERF_THRESHOLD}x")

    # Step 1: Load dataset
    tasks = load_dataset(dataset_path)
    print(f"  Loaded {len(tasks)} tasks from {dataset_path}\n")

    for idx, task in enumerate(tasks):
        task_name        = task.get("task_name", f"task_{idx}")
        problem_idx      = task.get("problem_idx", idx)
        canonical_code   = task["canonical_solution"]
        test_case        = task["test_case"]
        small_test_cases = task.get("small_test_cases", "")
        generator_code   = task.get("test_case_generator", "")
        tc_lines         = test_case.strip().split("\n")
        small_lines      = small_test_cases.strip().split("\n") if small_test_cases.strip() else []

        print(f"\n{'='*70}")
        print(f"  TASK {idx}: {task_name}  (problem_idx={problem_idx})")
        print(f"{'='*70}")

        llm_code: str | None = None
        last_error = ""
        attempts_used = 0
        tests_passed = False

        for attempt in range(1, MAX_RETRIES + 1):
            attempts_used = attempt

            # Step 2: Build prompt and call LLM
            prompt = (
                build_prompt(task)
                if attempt == 1
                else build_retry_prompt(task, last_error, attempt - 1)
            )

            print(f"\n  [1] PROMPT CONSTRUCTED ({len(prompt)} chars, attempt {attempt}/{MAX_RETRIES})")
            print(f"      Calling {MODEL} via Anthropic API ...")

            try:
                raw = call_llm(prompt, client)
            except Exception as exc:
                last_error = f"API error: {exc!r}"
                print(f"      FAILED: {last_error}")
                continue

            # Step 3: Extract code from LLM response
            try:
                llm_code = extract_code(raw)
            except ValueError as exc:
                last_error = str(exc)
                print(f"\n  [2] CODE EXTRACTED: FAILED — {last_error}")
                continue

            print(f"\n  [2] CODE EXTRACTED SUCCESSFULLY ({len(llm_code.splitlines())} lines)")

            # Step 4: Validate — three test suites

            # 4a: small_test_cases
            small_ok, small_msg = run_small_test_cases(llm_code, small_test_cases)
            if not small_ok:
                last_error = f"small_test_cases: {small_msg}"
                print(f"      Sanity check failed — retrying ...")
                continue

            # 4b: test_case (primary)
            ok, msg = validate_solution(llm_code, test_case)
            if not ok:
                last_error = f"test_case: {msg}"

            # 4c: test_case_generator (dynamic)
            gen_ok, gen_msg, _ = generate_and_run_dynamic_tests(
                llm_code, generator_code, num_cases=20,
            )

            # Print all 3 test results
            print(f"\n  [3] VALIDATION — TEST CASES:")
            print(f"      small_test_cases     ({len(small_lines):>3} assertions)  :  {'PASS' if small_ok else 'FAIL — ' + small_msg}")
            print(f"      test_case            ({len(tc_lines):>3} assertions)  :  {'PASS' if ok else 'FAIL — ' + msg}")
            print(f"      test_case_generator  ( 20 dynamic)       :  {'PASS' if gen_ok else 'FAIL — ' + gen_msg}")

            if not ok:
                print(f"\n      Primary test_case FAILED — {'retrying ...' if attempt < MAX_RETRIES else 'no retries left.'}")
                continue

            tests_passed = True
            break

        # Save generated code
        py_path = out / f"optimized_task_{idx}.py"
        if llm_code is not None:
            py_path.write_text(llm_code, encoding="utf-8")
        else:
            py_path.write_text(
                "# No valid code produced — all LLM attempts failed.\n",
                encoding="utf-8",
            )

        # Step 5: Benchmark (only if passed)
        canonical_ms: float | None = None
        llm_ms: float | None = None
        method_name, bench_args = extract_benchmark_target(test_case)

        if tests_passed and llm_code is not None:
            canonical_ms = benchmark_mean_ms(canonical_code, method_name, bench_args)
            llm_ms       = benchmark_mean_ms(llm_code, method_name, bench_args)
            ratio = llm_ms / canonical_ms if canonical_ms > 0 else float("inf")
            print(f"\n  [4] BENCHMARK COMPARISON ({BENCHMARK_RUNS} runs, method: {method_name}):")
            print(f"      Canonical : {canonical_ms:.6f} ms/call")
            print(f"      LLM       : {llm_ms:.6f} ms/call")
            print(f"      Ratio     : {ratio:.2f}x  (threshold: {PERF_THRESHOLD}x)")
        else:
            print(f"\n  [4] BENCHMARK: SKIPPED (correctness failed)")

        # Step 6: Accept/reject
        perf_ok = False
        if tests_passed and canonical_ms is not None and llm_ms is not None:
            perf_ok = performance_acceptable(canonical_ms, llm_ms)

        accepted = bool(tests_passed and perf_ok)

        print(f"\n  [5] ACCEPTED: {'YES' if accepted else 'NO'}", end="")
        if not tests_passed:
            print(f"  (reason: correctness failed)")
        elif not perf_ok:
            print(f"  (reason: performance regression)")
        else:
            print()

        entry = {
            "task_index": idx,
            "problem_idx": problem_idx,
            "task_name": task_name,
            "model": MODEL,
            "benchmark_runs": BENCHMARK_RUNS,
            "perf_threshold_multiplier": PERF_THRESHOLD,
            "benchmark_method": method_name,
            "benchmark_args_repr": repr(bench_args),
            "canonical_ms_mean": round(canonical_ms, 6) if canonical_ms is not None else None,
            "llm_ms_mean": round(llm_ms, 6) if llm_ms is not None else None,
            "tests_passed": tests_passed,
            "performance_within_threshold": perf_ok if tests_passed else None,
            "accepted": accepted,
            "attempts": attempts_used,
            "last_error": None if tests_passed else last_error,
        }
        results.append(entry)

    # Write final results JSON
    json_path = out / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # Final summary
    accepted_count = sum(1 for r in results if r["accepted"])
    rejected_count = len(results) - accepted_count

    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Tasks: {len(results)}  |  Accepted: {accepted_count}  |  Rejected: {rejected_count}")
    print(f"  Results: {json_path}")
    print(f"{'='*70}")



def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Code Generation Benchmark")
    parser.add_argument(
        "--dataset",
        default="./task_dataset.json",
        help="Path to task_dataset.json",
    )
    parser.add_argument(
        "--output",
        default="./output",
        help="Directory where results and generated files are written",
    )
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("Error: ANTHROPIC_API_KEY environment variable is not set.")

    run_pipeline(args.dataset, args.output)


if __name__ == "__main__":
    main()
