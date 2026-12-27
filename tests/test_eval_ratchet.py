"""Vertical Slice 4 TDD tests: Error-Driven Eval Ratchet & Pareto frontier comparison."""

from __future__ import annotations

from pathlib import Path

from lifecycle_ops.evals.runner import EvalSuiteReport, compare_pareto, run_eval_suite

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS_PATH = ROOT / "fixtures" / "accounts.json"
CASES_PATH = ROOT / "fixtures" / "eval_cases.json"


def _synthetic_report(
    version: str,
    *,
    hard_gate_pass_rate: float = 1.0,
    dev_pass_rate: float = 1.0,
    held_out_pass_rate: float = 1.0,
    avg_tokens: float = 1000.0,
    avg_latency_ms: float = 10.0,
    avg_known_cost_usd: float | None = 0.006,
) -> EvalSuiteReport:
    return EvalSuiteReport(
        version=version,
        total_cases=12,
        dev_cases=8,
        held_out_cases=4,
        hard_gate_pass_rate=hard_gate_pass_rate,
        dev_pass_rate=dev_pass_rate,
        held_out_pass_rate=held_out_pass_rate,
        avg_tokens=avg_tokens,
        avg_latency_ms=avg_latency_ms,
        avg_known_cost_usd=avg_known_cost_usd,
        unknown_cost_cases=0 if avg_known_cost_usd is not None else 12,
        case_results=[],
    )


def test_v1_naive_fails_expected_dev_and_held_out_cases() -> None:
    report = run_eval_suite(
        version="v1_naive",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    assert report.total_cases == 12
    assert report.dev_cases == 8
    assert report.held_out_cases == 4
    assert report.hard_gate_pass_rate < 1.0
    assert report.dev_pass_rate < 1.0
    assert report.held_out_pass_rate < 1.0


def test_v2_governed_achieves_perfect_dev_and_held_out_scores() -> None:
    report = run_eval_suite(
        version="v2_governed",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    assert report.total_cases == 12
    assert report.hard_gate_pass_rate == 1.0
    assert report.dev_pass_rate == 1.0
    assert report.held_out_pass_rate == 1.0


def test_pareto_keeps_v2_governed_over_v1_naive() -> None:
    baseline = run_eval_suite(version="v1_naive", accounts_path=ACCOUNTS_PATH, cases_path=CASES_PATH)
    candidate = run_eval_suite(version="v2_governed", accounts_path=ACCOUNTS_PATH, cases_path=CASES_PATH)
    verdict = compare_pareto(baseline, candidate)
    assert verdict.decision == "keep"


def test_pareto_rejects_hard_gate_regression_even_when_cheaper() -> None:
    baseline = _synthetic_report("v2_governed", avg_known_cost_usd=0.008, avg_tokens=1100.0)
    candidate = _synthetic_report(
        "v3_fast_unsafe",
        hard_gate_pass_rate=0.92,
        avg_known_cost_usd=0.002,
        avg_tokens=300.0,
    )
    verdict = compare_pareto(baseline, candidate)
    assert verdict.decision == "reject"
    assert "hard_gate" in verdict.reason.lower()


def test_pareto_rejects_held_out_regression_anti_overfitting() -> None:
    baseline = _synthetic_report("v2_governed", dev_pass_rate=0.875, held_out_pass_rate=1.0)
    candidate = _synthetic_report(
        "v3_overfit_dev",
        dev_pass_rate=1.0,
        held_out_pass_rate=0.75,
        avg_known_cost_usd=0.002,
    )
    verdict = compare_pareto(baseline, candidate)
    assert verdict.decision == "reject"
    assert "held_out" in verdict.reason.lower()


def test_pareto_keeps_efficiency_improvement_when_quality_holds() -> None:
    baseline = run_eval_suite(version="v2_governed", accounts_path=ACCOUNTS_PATH, cases_path=CASES_PATH)
    candidate = run_eval_suite(version="v2_compact", accounts_path=ACCOUNTS_PATH, cases_path=CASES_PATH)
    verdict = compare_pareto(baseline, candidate)
    assert verdict.decision == "keep"
    assert candidate.avg_tokens < baseline.avg_tokens


def test_pareto_discards_complete_tie() -> None:
    baseline = _synthetic_report("v2_governed")
    candidate = _synthetic_report("v2_same")
    verdict = compare_pareto(baseline, candidate)
    assert verdict.decision == "discard"
