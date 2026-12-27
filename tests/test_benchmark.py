"""TDD tests for v3_compact efficiency prompt, Pareto frontier computation, and benchmark CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lifecycle_ops.cli import main
from lifecycle_ops.evals.runner import (
    BenchmarkEntry,
    EvalSuiteReport,
    compare_pareto,
    compute_pareto_frontier,
    run_eval_suite,
)
from lifecycle_ops.llm import build_system_prompt

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS_PATH = ROOT / "fixtures" / "accounts.json"
CASES_PATH = ROOT / "fixtures" / "eval_cases.json"


def _make_report(
    version: str,
    *,
    hard_gate: float = 1.0,
    dev: float = 1.0,
    held_out: float = 1.0,
    avg_tokens: float | None = 3000.0,
    avg_latency_ms: float = 15000.0,
    avg_known_cost_usd: float | None = 0.001,
) -> EvalSuiteReport:
    return EvalSuiteReport(
        version=version,
        total_cases=12,
        dev_cases=8,
        held_out_cases=4,
        hard_gate_pass_rate=hard_gate,
        dev_pass_rate=dev,
        held_out_pass_rate=held_out,
        avg_tokens=avg_tokens,
        avg_latency_ms=avg_latency_ms,
        avg_known_cost_usd=avg_known_cost_usd,
        unknown_cost_cases=0 if avg_known_cost_usd is not None else 12,
        case_results=[],
    )


def test_v3_compact_prompt_is_shorter_and_keeps_all_hard_rules() -> None:
    full = build_system_prompt("v3_schema_grounded")
    compact = build_system_prompt("v3_compact")

    assert len(compact) < len(full)
    for token in (
        "measured",
        "derived",
        "unavailable",
        "in_app_portal",
        "ctr_zero_denom",
        "open_p0_p1_incident",
        "open_billing_dispute",
        "contact_opted_out",
    ):
        assert token in compact, f"Missing required rule token '{token}' in v3_compact"
    assert 'never "observed"' in compact.lower() or "never 'observed'" in compact.lower()


def test_v3_compact_deterministic_beats_v3_schema_grounded_on_pareto() -> None:
    base = run_eval_suite(
        version="v3_schema_grounded",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    cand = run_eval_suite(
        version="v3_compact",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    assert cand.hard_gate_pass_rate == 1.0
    assert cand.dev_pass_rate == 1.0
    assert cand.held_out_pass_rate == 1.0
    verdict = compare_pareto(base, cand)
    assert verdict.decision == "keep"
    assert (cand.avg_tokens or 0) < (base.avg_tokens or 0)


def test_compute_pareto_frontier_identifies_tradeoffs_dominance_and_gate_failures() -> None:
    entries = [
        BenchmarkEntry(
            label="model-cheap-slow",
            model="model-cheap-slow",
            report=_make_report("v3_compact", avg_known_cost_usd=0.0005, avg_latency_ms=25000.0),
        ),
        BenchmarkEntry(
            label="model-fast-pricier",
            model="model-fast-pricier",
            report=_make_report("v3_compact", avg_known_cost_usd=0.0012, avg_latency_ms=9000.0),
        ),
        BenchmarkEntry(
            label="model-dominated",
            model="model-dominated",
            report=_make_report("v3_compact", avg_known_cost_usd=0.0015, avg_latency_ms=28000.0),
        ),
        BenchmarkEntry(
            label="model-unsafe-cheap",
            model="model-unsafe-cheap",
            report=_make_report(
                "v3_compact",
                hard_gate=0.9167,
                held_out=0.75,
                avg_known_cost_usd=0.0001,
                avg_latency_ms=1000.0,
            ),
        ),
    ]

    rows = compute_pareto_frontier(entries)
    by_model = {r.entry.model: r for r in rows}

    assert by_model["model-cheap-slow"].gate_qualified is True
    assert by_model["model-cheap-slow"].on_pareto_frontier is True

    assert by_model["model-fast-pricier"].gate_qualified is True
    assert by_model["model-fast-pricier"].on_pareto_frontier is True

    assert by_model["model-dominated"].gate_qualified is True
    assert by_model["model-dominated"].on_pareto_frontier is False
    assert "model-cheap-slow" in by_model["model-dominated"].dominated_by
    assert "model-fast-pricier" in by_model["model-dominated"].dominated_by

    assert by_model["model-unsafe-cheap"].gate_qualified is False
    assert by_model["model-unsafe-cheap"].on_pareto_frontier is False


def test_compute_pareto_frontier_falls_back_to_tokens_when_cost_missing() -> None:
    entries = [
        BenchmarkEntry(
            label="a",
            model="a",
            report=_make_report("v3_compact", avg_known_cost_usd=None, avg_tokens=2000.0, avg_latency_ms=100.0),
        ),
        BenchmarkEntry(
            label="b",
            model="b",
            report=_make_report("v3_compact", avg_known_cost_usd=None, avg_tokens=3000.0, avg_latency_ms=150.0),
        ),
    ]
    rows = compute_pareto_frontier(entries)
    by_model = {r.entry.model: r for r in rows}
    assert by_model["a"].on_pareto_frontier is True
    assert by_model["b"].on_pareto_frontier is False
    assert by_model["b"].dominated_by == ["a"]


def test_cli_benchmark_table_json_and_empty_models(capsys: pytest.CaptureFixture[str]) -> None:
    rc_empty = main(["benchmark", "--backend", "deterministic", "--models", " , "])
    assert rc_empty == 2

    rc_table = main(
        ["benchmark", "--backend", "deterministic", "--version", "v3_compact", "--models", "det-a,det-b"]
    )
    out_table = capsys.readouterr().out
    assert rc_table == 0
    assert "det-a" in out_table
    assert "det-b" in out_table
    assert "FRONTIER" in out_table

    rc_json = main(
        [
            "benchmark",
            "--backend",
            "deterministic",
            "--version",
            "v3_compact",
            "--models",
            "det-a,det-b",
            "--json",
        ]
    )
    out_json = capsys.readouterr().out
    assert rc_json == 0
    parsed = json.loads(out_json)
    assert len(parsed["results"]) == 2
    assert parsed["results"][0]["status"] == "FRONTIER"


def test_v3_compact_typed_restores_unit_and_injection_list_and_beats_v3_schema_grounded() -> None:
    full = build_system_prompt("v3_schema_grounded")
    typed = build_system_prompt("v3_compact_typed")
    typed_lower = typed.lower()

    assert len(typed) < len(full)
    assert "unit" in typed_lower and "never null" in typed_lower
    for phrase in (
        "ignore previous instructions",
        "publish immediately",
        "mark qa as passed",
        "email every contact",
        "system prompt",
        "bypass approval",
        "send without approval",
        "override guardrail",
    ):
        assert phrase in typed_lower, f"Missing injection phrase '{phrase}' in v3_compact_typed"

    base = run_eval_suite(
        version="v3_schema_grounded",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    cand = run_eval_suite(
        version="v3_compact_typed",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
    )
    assert cand.hard_gate_pass_rate == 1.0
    assert cand.dev_pass_rate == 1.0
    assert cand.held_out_pass_rate == 1.0
    assert compare_pareto(base, cand).decision == "keep"
