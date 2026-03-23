"""
Edge case tests for the LLM benchmark pipeline — using the real Claude API.

Every test makes real Anthropic API calls to Claude Sonnet.  Targeted
interceptions (patching extract_code or config values) are applied only
where necessary to trigger the specific failure condition being tested.

Run:  python test_edge_cases.py

Artifacts (each run):
  output_edgecases/<scenario>/benchmark_results.json
  output_edgecases/<scenario>/optimized_task_0.py
  output_edgecases/EDGE_CASES_SUMMARY.json   — aggregate only; open subfolders for each test
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import pipeline

TOTAL_EDGE_TESTS = 8
PASSED = 0
FAILED = 0
TEST_SUMMARY: list[dict] = []

EDGE_OUTPUT_DIR = Path(__file__).parent / "output_edgecases"


def _resolve_dataset_path() -> Path:
    """
    Prefer task_dataset.json next to this script (llm-benchmark_task/),
    else one level up (e.g. repo root when only a copy exists there).
    """
    here = Path(__file__).resolve().parent
    local = here / "task_dataset.json"
    if local.is_file():
        return local
    parent = here.parent / "task_dataset.json"
    if parent.is_file():
        return parent
    raise FileNotFoundError(
        f"task_dataset.json not found at {local} or {parent}"
    )

_ORIG_API_KEY = ""
_ORIG_MODEL = ""
REAL_TASK: dict = {}


def _load_env():
    """Push .env values into os.environ so the API key is available."""
    env_path = Path(__file__).parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def _first_task() -> dict:
    """Return the first task from the real task_dataset.json."""
    path = _resolve_dataset_path()
    with open(path, encoding="utf-8") as f:
        return json.load(f)[0]


def _write_dataset(tasks: list[dict]) -> str:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(tasks, tmp)
    tmp.close()
    return tmp.name


def _reset_pipeline(overrides: dict | None = None):
    """Restore pipeline module-level config to defaults, then apply overrides."""
    os.environ["ANTHROPIC_API_KEY"] = _ORIG_API_KEY
    pipeline.MODEL = _ORIG_MODEL
    pipeline.MAX_RETRIES = 3
    pipeline.BENCHMARK_RUNS = 5
    pipeline.PERF_THRESHOLD = 2.0

    if overrides:
        for k, v in overrides.items():
            if k == "MODEL":
                pipeline.MODEL = v
            elif k == "MAX_RETRIES":
                pipeline.MAX_RETRIES = int(v)
            elif k == "BENCHMARK_RUNS":
                pipeline.BENCHMARK_RUNS = int(v)
            elif k == "PERF_THRESHOLD":
                pipeline.PERF_THRESHOLD = float(v)


def run_edge(tasks, label, overrides=None):
    """Run pipeline end-to-end with real LLM; return (results, output_dir)."""
    ds = _write_dataset(tasks)
    out = str(EDGE_OUTPUT_DIR / label)
    Path(out).mkdir(parents=True, exist_ok=True)

    _reset_pipeline(overrides)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pipeline.run_pipeline(ds, out)

    rp = Path(out) / "benchmark_results.json"
    results = json.loads(rp.read_text()) if rp.exists() else []
    os.unlink(ds)
    return results, out


def _finalize_test(
    num: int,
    title: str,
    pipeline_accepted: bool,
    checks: list[tuple[str, bool]],
    extra: dict | None = None,
) -> None:
    """One-line outcome + update PASS/FAIL counts (one unit per test)."""
    global PASSED, FAILED
    failed_names = [n for n, ok in checks if not ok]
    checks_ok = len(failed_names) == 0
    if checks_ok:
        PASSED += 1
    else:
        FAILED += 1

    pl = "ACCEPTED" if pipeline_accepted else "REJECTED"
    chk = "OK" if checks_ok else "FAIL: " + ", ".join(failed_names)
    print(f"  [{num}/{TOTAL_EDGE_TESTS}] {title}  |  pipeline {pl}  |  checks {chk}")

    row = {
        "id": num,
        "title": title,
        "pipeline_accepted": pipeline_accepted,
        "checks_ok": checks_ok,
        "failed_checks": failed_names,
        **(extra or {}),
    }
    TEST_SUMMARY.append(row)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_force_test_failure():
    wrong_code = (
        "class Solution:\n"
        "    def lengthOfLongestSubstring(self, s: str) -> int:\n"
        "        return 0\n"
    )

    def _return_wrong(_resp):
        return wrong_code

    with patch.object(pipeline, "extract_code", side_effect=_return_wrong):
        results, out = run_edge(
            [REAL_TASK],
            "test_1_force_test_failure",
            {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
        )

    r = results[0]
    checks = [
        ("rejected", r["accepted"] is False),
        ("tests_passed False", r["tests_passed"] is False),
        ("benchmark skipped", r["canonical_ms_mean"] is None and r["llm_ms_mean"] is None),
        ("last_error set", r["last_error"] is not None and len(r["last_error"]) > 0),
        ("3 retries", r["attempts"] == 3),
    ]
    _finalize_test(
        1,
        "Force test failure (code swapped)",
        r["accepted"],
        checks,
        {"output_dir": out, "last_error": (r.get("last_error") or "")[:200]},
    )


def test_force_perf_regression():
    results, out = run_edge(
        [REAL_TASK],
        "test_2_perf_regression",
        {"PERF_THRESHOLD": "0.001", "BENCHMARK_RUNS": "3", "MAX_RETRIES": "3"},
    )

    r = results[0]
    if r["tests_passed"]:
        checks = [
            ("rejected on perf", r["accepted"] is False),
            ("perf threshold fail", r["performance_within_threshold"] is False),
        ]
    else:
        checks = [("rejected (correctness)", r["accepted"] is False)]

    _finalize_test(
        2,
        "Performance regression (tight threshold)",
        r["accepted"],
        checks,
        {"output_dir": out},
    )


def test_invalid_api_key():
    ds = _write_dataset([REAL_TASK])
    out = str(EDGE_OUTPUT_DIR / "test_3_invalid_api_key")
    Path(out).mkdir(parents=True, exist_ok=True)

    saved_key = os.environ.get("ANTHROPIC_API_KEY", "")
    try:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-INVALID-KEY-12345"
        pipeline.MODEL = _ORIG_MODEL
        pipeline.MAX_RETRIES = 2
        pipeline.BENCHMARK_RUNS = 3
        pipeline.PERF_THRESHOLD = 2.0

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pipeline.run_pipeline(ds, out)
    finally:
        os.environ["ANTHROPIC_API_KEY"] = saved_key

    rp = Path(out) / "benchmark_results.json"
    results = json.loads(rp.read_text()) if rp.exists() else []
    r = results[0]
    checks = [
        ("rejected", r["accepted"] is False),
        ("tests_passed False", r["tests_passed"] is False),
        ("last_error set", r["last_error"] is not None and len(r["last_error"]) > 0),
        ("benchmark skipped", r["canonical_ms_mean"] is None),
    ]
    _finalize_test(
        3,
        "Invalid API key",
        r["accepted"],
        checks,
        {"output_dir": out},
    )
    os.unlink(ds)


def test_retry_mechanism():
    real_extract = pipeline.extract_code
    counter = {"n": 0}

    def _flaky(response):
        counter["n"] += 1
        if counter["n"] <= 2:
            raise ValueError(
                f"Simulated extraction failure (attempt {counter['n']})"
            )
        return real_extract(response)

    with patch.object(pipeline, "extract_code", side_effect=_flaky):
        results, out = run_edge(
            [REAL_TASK],
            "test_4_retry_mechanism",
            {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
        )

    r = results[0]
    checks = [("3 attempts", r["attempts"] == 3)]
    _finalize_test(
        4,
        "Retry mechanism (extraction fails 2×)",
        r["accepted"],
        checks,
        {"output_dir": out, "tests_passed": r["tests_passed"]},
    )


def test_missing_small_tests():
    task = REAL_TASK.copy()
    task["small_test_cases"] = ""

    results, out = run_edge(
        [task],
        "test_5_missing_small_tests",
        {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
    )

    r = results[0]
    checks = [("completed", True)]
    _finalize_test(
        5,
        "Missing small_test_cases",
        r["accepted"],
        checks,
        {"output_dir": out},
    )


def test_missing_generator():
    task = REAL_TASK.copy()
    task["test_case_generator"] = ""

    results, out = run_edge(
        [task],
        "test_6_missing_generator",
        {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
    )

    r = results[0]
    checks = [("completed", True)]
    _finalize_test(
        6,
        "Missing test_case_generator",
        r["accepted"],
        checks,
        {"output_dir": out},
    )


def test_code_extraction_failure():
    _real_call_llm = pipeline.call_llm

    def _llm_returns_prose(prompt, client):
        _real_call_llm(prompt, client)
        return (
            "I think the best approach for this problem involves a sliding "
            "window technique. Let me explain step by step without writing "
            "any code blocks. First, maintain two pointers..."
        )

    with patch.object(pipeline, "call_llm", side_effect=_llm_returns_prose):
        results, out = run_edge(
            [REAL_TASK],
            "test_7_extraction_failure",
            {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
        )

    r = results[0]
    le = (r["last_error"] or "").lower()
    checks = [
        ("rejected", r["accepted"] is False),
        ("tests_passed False", r["tests_passed"] is False),
        ("error mentions extract/code", "extract" in le or "code" in le),
    ]
    _finalize_test(
        7,
        "Code extraction failure (prose response)",
        r["accepted"],
        checks,
        {"output_dir": out},
    )


def test_all_retries_exhausted():
    def _always_fail(_resp):
        raise ValueError("Simulated: could not extract code from response")

    with patch.object(pipeline, "extract_code", side_effect=_always_fail):
        results, out = run_edge(
            [REAL_TASK],
            "test_8_all_retries_exhausted",
            {"MAX_RETRIES": "3", "BENCHMARK_RUNS": "5"},
        )

    r = results[0]
    placeholder = (Path(out) / "optimized_task_0.py").read_text()
    checks = [
        ("rejected", r["accepted"] is False),
        ("3 retries", r["attempts"] == 3),
        ("tests_passed False", r["tests_passed"] is False),
        ("benchmark skipped", r["canonical_ms_mean"] is None),
        ("last_error set", r["last_error"] is not None and len(r["last_error"]) > 0),
        (
            "placeholder file",
            "No valid code" in placeholder or "class Solution" in placeholder,
        ),
    ]
    _finalize_test(
        8,
        "All retries exhausted",
        r["accepted"],
        checks,
        {"output_dir": out},
    )


def _write_output_summaries():
    """Write EDGE_CASES_SUMMARY.json under output_edgecases/."""
    EDGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    accepted_by_pipeline = sum(1 for t in TEST_SUMMARY if t["pipeline_accepted"])
    rejected_by_pipeline = len(TEST_SUMMARY) - accepted_by_pipeline

    payload = {
        "generated_at_utc": ts,
        "model": _ORIG_MODEL,
        "dataset_task_sample": REAL_TASK.get("task_name", ""),
        "totals": {
            "edge_tests_run": len(TEST_SUMMARY),
            "edge_tests_checks_passed": PASSED,
            "edge_tests_checks_failed": FAILED,
            "pipeline_accepted_count": accepted_by_pipeline,
            "pipeline_rejected_count": rejected_by_pipeline,
        },
        "artifacts_note": (
            "Each scenario run writes a subfolder under output_edgecases/ containing "
            "benchmark_results.json and optimized_task_0.py. This file is the aggregate summary only."
        ),
        "tests": [
            {
                "id": t["id"],
                "title": t["title"],
                "pipeline_accepted": t["pipeline_accepted"],
                "edge_checks_ok": t["checks_ok"],
                "failed_checks": t.get("failed_checks", []),
                "output_dir": t.get("output_dir", ""),
                "files_in_dir": ["benchmark_results.json", "optimized_task_0.py"],
            }
            for t in TEST_SUMMARY
        ],
    }

    json_path = EDGE_OUTPUT_DIR / "EDGE_CASES_SUMMARY.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return json_path


if __name__ == "__main__":
    _load_env()

    _ORIG_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
    _ORIG_MODEL = os.getenv("MODEL", "claude-sonnet-4-5")

    if not _ORIG_API_KEY or _ORIG_API_KEY.startswith("your_"):
        sys.exit("Error: ANTHROPIC_API_KEY not set in .env — required for real LLM calls")

    REAL_TASK = _first_task()
    EDGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("EDGE CASE SUITE (real LLM) —", _ORIG_MODEL, "|", REAL_TASK.get("task_name", ""))

    test_force_test_failure()
    test_force_perf_regression()
    test_invalid_api_key()
    test_retry_mechanism()
    test_missing_small_tests()
    test_missing_generator()
    test_code_extraction_failure()
    test_all_retries_exhausted()

    _reset_pipeline()

    jpath = _write_output_summaries()

    accepted_n = sum(1 for t in TEST_SUMMARY if t["pipeline_accepted"])
    root = EDGE_OUTPUT_DIR.resolve()
    print()
    print(
        f"Summary: pipeline {accepted_n} ACCEPTED / {len(TEST_SUMMARY) - accepted_n} REJECTED  |  "
        f"edge checks {PASSED}/{TOTAL_EDGE_TESTS} tests passed"
    )
    print()
    print(f"Artifacts under {root}/")
    print(f"  • {jpath.name}  (aggregate summary for all scenarios)")
    print(
        f"  • {len(TEST_SUMMARY)} scenario folders — each has benchmark_results.json + optimized_task_0.py:"
    )
    for t in TEST_SUMMARY:
        folder = Path(t.get("output_dir", "")).name or "(unknown)"
        print(f"      {folder}/")

    sys.exit(1 if FAILED > 0 else 0)
