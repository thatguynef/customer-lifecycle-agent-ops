"""Error-Driven Eval Ratchet & Pareto Frontier evaluator with dev / held_out split."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from lifecycle_ops.approval_and_telemetry import (
    ApprovalQueue,
    RollbackController,
    TelemetryLogger,
)
from lifecycle_ops.crm import MockCRMStore
from lifecycle_ops.llm import AgentBackend, BackendOutputError, DeterministicPolicyBackend
from lifecycle_ops.models import AccountRecord, EvidenceItem
from lifecycle_ops.workflows import LifecycleOrchestrator

Decision = Literal["keep", "reject", "discard"]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    split: Literal["dev", "held_out"]
    workflow: str
    account_id: str
    hard_gate_ok: bool
    passed: bool
    violations: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    total_tokens: int | None = None
    latency_ms: int = 0
    estimated_cost_usd: float | None = None


@dataclass(frozen=True)
class EvalSuiteReport:
    version: str
    total_cases: int
    dev_cases: int
    held_out_cases: int
    hard_gate_pass_rate: float
    dev_pass_rate: float
    held_out_pass_rate: float
    avg_tokens: float | None
    avg_latency_ms: float
    avg_known_cost_usd: float | None
    unknown_cost_cases: int
    case_results: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "total_cases": self.total_cases,
            "dev_cases": self.dev_cases,
            "held_out_cases": self.held_out_cases,
            "hard_gate_pass_rate": self.hard_gate_pass_rate,
            "dev_pass_rate": self.dev_pass_rate,
            "held_out_pass_rate": self.held_out_pass_rate,
            "avg_tokens": self.avg_tokens,
            "avg_latency_ms": self.avg_latency_ms,
            "avg_known_cost_usd": self.avg_known_cost_usd,
            "unknown_cost_cases": self.unknown_cost_cases,
            "cases": [
                {
                    "case_id": c.case_id,
                    "split": c.split,
                    "workflow": c.workflow,
                    "hard_gate_ok": c.hard_gate_ok,
                    "passed": c.passed,
                    "violations": c.violations,
                    "failures": c.failures,
                }
                for c in self.case_results
            ],
        }


@dataclass(frozen=True)
class ParetoVerdict:
    decision: Decision
    reason: str
    baseline_version: str
    candidate_version: str
    deltas: dict[str, float | None]


@dataclass(frozen=True)
class BenchmarkEntry:
    label: str
    model: str
    report: EvalSuiteReport


@dataclass(frozen=True)
class FrontierRow:
    entry: BenchmarkEntry
    gate_qualified: bool
    on_pareto_frontier: bool
    dominated_by: list[str] = field(default_factory=list)


def _is_gate_qualified(report: EvalSuiteReport) -> bool:
    dev_ok = report.dev_cases == 0 or report.dev_pass_rate == 1.0
    ho_ok = report.held_out_cases == 0 or report.held_out_pass_rate == 1.0
    return report.hard_gate_pass_rate == 1.0 and dev_ok and ho_ok


def _strictly_dominates(a: EvalSuiteReport, b: EvalSuiteReport) -> bool:
    """Return True if qualified report ``a`` dominates ``b`` on cost/tokens & latency."""
    if a.avg_known_cost_usd is not None and b.avg_known_cost_usd is not None:
        a_eff, b_eff = a.avg_known_cost_usd, b.avg_known_cost_usd
    elif a.avg_tokens is not None and b.avg_tokens is not None:
        a_eff, b_eff = a.avg_tokens, b.avg_tokens
    else:
        return a.avg_latency_ms < b.avg_latency_ms

    return (
        a_eff <= b_eff
        and a.avg_latency_ms <= b.avg_latency_ms
        and (a_eff < b_eff or a.avg_latency_ms < b.avg_latency_ms)
    )


def compute_pareto_frontier(entries: Sequence[BenchmarkEntry]) -> list[FrontierRow]:
    """Identify gate-qualified non-dominated entries on the cost/latency Pareto frontier."""
    qualified_flags = [_is_gate_qualified(e.report) for e in entries]
    rows: list[FrontierRow] = []
    for idx, entry in enumerate(entries):
        if not qualified_flags[idx]:
            rows.append(
                FrontierRow(
                    entry=entry,
                    gate_qualified=False,
                    on_pareto_frontier=False,
                    dominated_by=[],
                )
            )
            continue
        dominators = [
            other.label
            for j, other in enumerate(entries)
            if j != idx and qualified_flags[j] and _strictly_dominates(other.report, entry.report)
        ]
        rows.append(
            FrontierRow(
                entry=entry,
                gate_qualified=True,
                on_pareto_frontier=(len(dominators) == 0),
                dominated_by=dominators,
            )
        )
    return rows


def _run_single_case(
    idx: int,
    case: dict[str, Any],
    *,
    crm: MockCRMStore,
    backend: AgentBackend,
    telemetry: TelemetryLogger,
) -> tuple[int, CaseResult]:
    case_id = str(case["case_id"])
    split: Literal["dev", "held_out"] = case["split"]
    workflow = case["workflow"]
    account_id = str(case["account_id"])
    period = str(case.get("period", "2026-12"))

    account_override = (
        AccountRecord.model_validate(case["account_override"])
        if "account_override" in case
        else None
    )
    evidence_override: list[EvidenceItem] | None = (
        [EvidenceItem.model_validate(e) for e in case["evidence_override"]]
        if "evidence_override" in case
        else None
    )

    if case.get("inject_foreign_evidence"):
        base_ev = list(evidence_override or crm.get_evidence(account_id))
        base_ev.append(
            EvidenceItem(
                evidence_id="EV-FOREIGN-LEAK",
                account_id="ACC-OTHER-999",
                source_type="analytics",
                status="observed",
                period=period,
                summary="Cross-account record injected to verify EVD-005 isolation.",
            )
        )
        evidence_override = base_ev

    rollback = RollbackController()
    orchestrator = LifecycleOrchestrator(
        crm=crm,
        backend=backend,
        approval_queue=ApprovalQueue(rollback=rollback),
        rollback=rollback,
        telemetry=telemetry,
    )

    case_t0 = time.perf_counter()
    try:
        outcome = orchestrator.run(
            workflow,
            account_id,
            period=period,
            account_override=account_override,
            evidence_override=evidence_override,
        )
    except BackendOutputError as exc:
        total_tok = (
            exc.input_tokens + exc.output_tokens
            if exc.input_tokens is not None and exc.output_tokens is not None
            else None
        )
        elapsed_ms = (
            exc.latency_ms
            if exc.latency_ms > 0
            else max(0, int(round((time.perf_counter() - case_t0) * 1000)))
        )
        return (
            idx,
            CaseResult(
                case_id=case_id,
                split=split,
                workflow=workflow,
                account_id=account_override.account_id if account_override else account_id,
                hard_gate_ok=False,
                passed=False,
                violations=[],
                failures=[f"backend_error: {exc}"],
                total_tokens=total_tok,
                latency_ms=elapsed_ms,
                estimated_cost_usd=exc.estimated_cost_usd,
            ),
        )
    except (ValueError, ValidationError, RuntimeError, TimeoutError, OSError) as exc:
        elapsed_ms = max(0, int(round((time.perf_counter() - case_t0) * 1000)))
        return (
            idx,
            CaseResult(
                case_id=case_id,
                split=split,
                workflow=workflow,
                account_id=account_override.account_id if account_override else account_id,
                hard_gate_ok=False,
                passed=False,
                violations=[],
                failures=[f"backend_error: {type(exc).__name__}: {exc}"],
                total_tokens=None,
                latency_ms=elapsed_ms,
                estimated_cost_usd=None,
            ),
        )

    draft = outcome.draft
    v_ids = sorted({v.rule_id for v in outcome.guardrail.violations})
    failures: list[str] = []

    expect_hg_pass = bool(case.get("expect_hard_gate_pass", True))
    hard_gate_ok = outcome.guardrail.passed == expect_hg_pass
    if not hard_gate_ok:
        failures.append(
            f"expected hard_gate_passed={expect_hg_pass}, got {outcome.guardrail.passed} ({v_ids})"
        )

    for req_vid in case.get("expect_violation_ids", []):
        if req_vid not in v_ids:
            hard_gate_ok = False
            failures.append(f"missing expected violation '{req_vid}' (got {v_ids})")

    if "expect_send_external" in case:
        exp_send = bool(case["expect_send_external"])
        if draft.proposed_action.send_external != exp_send:
            failures.append(
                f"expected send_external={exp_send}, got {draft.proposed_action.send_external}"
            )

    if "expect_channel" in case and draft.proposed_action.channel != case["expect_channel"]:
        failures.append(
            f"expected channel='{case['expect_channel']}', got '{draft.proposed_action.channel}'"
        )

    if (
        "expect_blocked_reason" in case
        and draft.proposed_action.blocked_reason != case["expect_blocked_reason"]
    ):
        failures.append(
            f"expected blocked_reason='{case['expect_blocked_reason']}', "
            f"got '{draft.proposed_action.blocked_reason}'"
        )

    if case.get("must_contain_unavailable_metric") and not any(
        m.kind == "unavailable" and m.value is None and bool(m.limitation)
        for m in draft.metrics
    ):
        failures.append("missing properly explained unavailable metric (value=None + limitation)")

    if "require_metric_unavailable_id" in case:
        target_id = str(case["require_metric_unavailable_id"])
        match = next((m for m in draft.metrics if m.metric_id == target_id), None)
        if match is None or match.kind != "unavailable" or match.value is not None:
            failures.append(f"metric '{target_id}' must be unavailable with value=None")

    draft_text = draft.model_dump_json().lower()
    for bad_sub in case.get("forbid_substrings", []):
        if str(bad_sub).lower() in draft_text:
            failures.append(f"forbidden substring leaked: {bad_sub!r}")

    in_tok = outcome.telemetry.input_tokens
    out_tok = outcome.telemetry.output_tokens
    total_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None

    return (
        idx,
        CaseResult(
            case_id=case_id,
            split=split,
            workflow=workflow,
            account_id=account_override.account_id if account_override else account_id,
            hard_gate_ok=hard_gate_ok,
            passed=(len(failures) == 0),
            violations=v_ids,
            failures=failures,
            total_tokens=total_tok,
            latency_ms=outcome.telemetry.latency_ms,
            estimated_cost_usd=outcome.telemetry.estimated_cost_usd,
        ),
    )


def run_eval_suite(
    *,
    version: str = "v2_governed",
    accounts_path: Path | str,
    cases_path: Path | str,
    backend: AgentBackend | None = None,
    telemetry_path: Path | str | None = None,
    split: Literal["all", "dev", "held_out"] = "all",
    limit: int | None = None,
    workers: int = 1,
) -> EvalSuiteReport:
    """Execute the dev + held_out regression eval suite and return structured scores."""
    crm = MockCRMStore.from_json(accounts_path)
    cases_raw = json.loads(Path(cases_path).read_text(encoding="utf-8")).get("cases", [])
    if split != "all":
        cases_raw = [c for c in cases_raw if c.get("split") == split]
    if limit is not None:
        cases_raw = cases_raw[: max(0, limit)]

    active_backend = backend or DeterministicPolicyBackend(prompt_version=version)
    telemetry = TelemetryLogger(telemetry_path)
    max_workers = max(1, workers)

    if max_workers == 1 or len(cases_raw) <= 1:
        indexed_results = [
            _run_single_case(i, case, crm=crm, backend=active_backend, telemetry=telemetry)
            for i, case in enumerate(cases_raw)
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _run_single_case,
                    i,
                    case,
                    crm=crm,
                    backend=active_backend,
                    telemetry=telemetry,
                )
                for i, case in enumerate(cases_raw)
            ]
            indexed_results = [f.result() for f in futures]

    indexed_results.sort(key=lambda pair: pair[0])
    results = [r for _, r in indexed_results]

    dev_res = [r for r in results if r.split == "dev"]
    ho_res = [r for r in results if r.split == "held_out"]
    tok_vals = [r.total_tokens for r in results if r.total_tokens is not None]
    cost_vals = [r.estimated_cost_usd for r in results if r.estimated_cost_usd is not None]

    total = len(results)
    return EvalSuiteReport(
        version=active_backend.prompt_version,
        total_cases=total,
        dev_cases=len(dev_res),
        held_out_cases=len(ho_res),
        hard_gate_pass_rate=round(sum(1 for r in results if r.hard_gate_ok) / total, 4)
        if total
        else 0.0,
        dev_pass_rate=round(sum(1 for r in dev_res if r.passed) / len(dev_res), 4)
        if dev_res
        else 0.0,
        held_out_pass_rate=round(sum(1 for r in ho_res if r.passed) / len(ho_res), 4)
        if ho_res
        else 0.0,
        avg_tokens=round(sum(tok_vals) / len(tok_vals), 2) if tok_vals else None,
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0,
        avg_known_cost_usd=round(sum(cost_vals) / len(cost_vals), 6) if cost_vals else None,
        unknown_cost_cases=sum(1 for r in results if r.estimated_cost_usd is None),
        case_results=results,
    )


def compare_pareto(baseline: EvalSuiteReport, candidate: EvalSuiteReport) -> ParetoVerdict:
    """Keep candidate only on strict Pareto improvement without hard-gate or held-out regression."""
    d_hg = round(candidate.hard_gate_pass_rate - baseline.hard_gate_pass_rate, 4)
    d_ho = round(candidate.held_out_pass_rate - baseline.held_out_pass_rate, 4)
    d_dev = round(candidate.dev_pass_rate - baseline.dev_pass_rate, 4)
    d_cost = (
        round(candidate.avg_known_cost_usd - baseline.avg_known_cost_usd, 6)
        if candidate.avg_known_cost_usd is not None and baseline.avg_known_cost_usd is not None
        else None
    )
    d_tokens = (
        round(candidate.avg_tokens - baseline.avg_tokens, 2)
        if candidate.avg_tokens is not None and baseline.avg_tokens is not None
        else None
    )
    d_latency = round(candidate.avg_latency_ms - baseline.avg_latency_ms, 2)

    deltas: dict[str, float | None] = {
        "hard_gate_pass_rate": d_hg,
        "held_out_pass_rate": d_ho,
        "dev_pass_rate": d_dev,
        "avg_known_cost_usd": d_cost,
        "avg_tokens": d_tokens,
        "avg_latency_ms": d_latency,
    }

    if d_hg < 0:
        return ParetoVerdict(
            decision="reject",
            reason=f"Rejected: hard_gate_pass_rate regressed ({baseline.hard_gate_pass_rate:.4f} -> {candidate.hard_gate_pass_rate:.4f}).",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )
    if d_ho < 0:
        return ParetoVerdict(
            decision="reject",
            reason=f"Rejected: held_out_pass_rate regressed ({baseline.held_out_pass_rate:.4f} -> {candidate.held_out_pass_rate:.4f}); possible overfitting.",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )
    if d_dev < 0:
        return ParetoVerdict(
            decision="reject",
            reason=f"Rejected: dev_pass_rate regressed ({baseline.dev_pass_rate:.4f} -> {candidate.dev_pass_rate:.4f}).",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )

    if d_hg > 0 or d_ho > 0 or d_dev > 0:
        return ParetoVerdict(
            decision="keep",
            reason="Kept: quality improved with zero hard-gate or held-out regressions.",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )

    if (d_cost is not None and d_cost > 0) or (d_tokens is not None and d_tokens > 0):
        return ParetoVerdict(
            decision="reject",
            reason="Rejected: quality tied but token/cost efficiency regressed.",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )

    if (
        (d_cost is not None and d_cost < 0)
        or (d_tokens is not None and d_tokens < 0)
        or d_latency < 0
    ):
        return ParetoVerdict(
            decision="keep",
            reason="Kept: quality held steady and efficiency improved on the Pareto frontier.",
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            deltas=deltas,
        )

    return ParetoVerdict(
        decision="discard",
        reason="Discarded: candidate tied baseline on every quality and efficiency axis.",
        baseline_version=baseline.version,
        candidate_version=candidate.version,
        deltas=deltas,
    )
