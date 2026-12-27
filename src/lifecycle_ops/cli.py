"""CLI entrypoint for customer-lifecycle-agent-ops."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lifecycle_ops.approval_and_telemetry import ApprovalQueue, RollbackController, TelemetryLogger
from lifecycle_ops.crm import MockCRMStore
from lifecycle_ops.evals.runner import (
    BenchmarkEntry,
    EvalSuiteReport,
    FrontierRow,
    compare_pareto,
    compute_pareto_frontier,
    run_eval_suite,
)
from lifecycle_ops.llm import (
    DEFAULT_OPENCODE_BASE_URL,
    AgentBackend,
    ClaudeToolBackend,
    DeterministicPolicyBackend,
    OpenAICompatibleBackend,
)
from lifecycle_ops.workflows import LifecycleOrchestrator

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACCOUNTS = DEFAULT_ROOT / "fixtures" / "accounts.json"
DEFAULT_CASES = DEFAULT_ROOT / "fixtures" / "eval_cases.json"


def _build_backend(
    backend_name: str,
    *,
    prompt_version: str,
    model: str | None = None,
    base_url: str | None = None,
) -> AgentBackend:
    if backend_name == "deterministic":
        return DeterministicPolicyBackend(prompt_version=prompt_version)
    if backend_name == "opencode-api":
        if not model:
            raise ValueError("--model is required when using --backend opencode-api.")
        return OpenAICompatibleBackend(
            model=model,
            base_url=base_url,
            prompt_version=prompt_version,
        )
    if backend_name == "claude":
        kwargs: dict[str, str] = {"prompt_version": prompt_version}
        if model:
            kwargs["model"] = model
        return ClaudeToolBackend(**kwargs)
    raise ValueError(f"Unsupported backend: {backend_name}")


def _print_eval_report(report: EvalSuiteReport) -> None:
    print(
        f"=== Eval Suite: {report.version} "
        f"({report.total_cases} cases: {report.dev_cases} dev / {report.held_out_cases} held_out) ==="
    )
    print(f"  Hard-Gate Pass Rate : {report.hard_gate_pass_rate * 100:.1f}%")
    print(f"  Dev Pass Rate       : {report.dev_pass_rate * 100:.1f}%")
    print(f"  Held-Out Pass Rate  : {report.held_out_pass_rate * 100:.1f}%")
    tok_str = f"{report.avg_tokens:.1f}" if report.avg_tokens is not None else "unknown"
    cost_str = f"${report.avg_known_cost_usd:.5f}" if report.avg_known_cost_usd is not None else "unknown"
    print(f"  Avg Tokens          : {tok_str}")
    print(f"  Avg Latency         : {report.avg_latency_ms:.2f} ms")
    print(f"  Avg Known Cost/Case : {cost_str} (unknown={report.unknown_cost_cases})")

    for c in report.case_results:
        status = "PASS" if c.passed else "FAIL"
        detail = (
            "; ".join(c.failures)
            if c.failures
            else (f"caught={c.violations}" if c.violations else "clean")
        )
        print(f"  [{status}] {c.case_id} ({c.split:8s}) {c.workflow:28s} {detail}")


def _print_benchmark_table(rows: Sequence[FrontierRow], *, prompt_version: str) -> None:
    print(f"=== Multi-Model Pareto Benchmark ({prompt_version}) ===")
    print(
        f"{'Model':24s} {'HG':>6s} {'Dev':>6s} {'HO':>6s} "
        f"{'Tokens':>8s} {'Latency(ms)':>11s} {'Cost($)':>10s}  {'Status'}"
    )
    print("-" * 88)
    for row in rows:
        r = row.entry.report
        tok = f"{r.avg_tokens:.0f}" if r.avg_tokens is not None else "unknown"
        cost = f"{r.avg_known_cost_usd:.5f}" if r.avg_known_cost_usd is not None else "unknown"
        if not row.gate_qualified:
            status = "FAILED_GATE"
        elif row.on_pareto_frontier:
            status = "FRONTIER"
        else:
            status = f"DOMINATED ({','.join(row.dominated_by)})"
        print(
            f"{row.entry.model:24s} {r.hard_gate_pass_rate * 100:5.1f}% "
            f"{r.dev_pass_rate * 100:5.1f}% {r.held_out_pass_rate * 100:5.1f}% "
            f"{tok:>8s} {r.avg_latency_ms:11.1f} {cost:>10s}  {status}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lifecycle-ops",
        description="Governed customer lifecycle agent orchestration & Error-Driven Eval Ratchet.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run the dev + held_out regression eval suite.")
    p_eval.add_argument(
        "--version",
        default="v2_governed",
        help="Policy version (v1_naive, v2_governed, v2_compact, v3_schema_grounded, v3_compact, v3_compact_typed).",
    )
    p_eval.add_argument(
        "--backend",
        default="deterministic",
        choices=["deterministic", "opencode-api", "claude"],
        help="Execution backend.",
    )
    p_eval.add_argument("--model", default=None, help="Model ID for live backends (required for opencode-api).")
    p_eval.add_argument(
        "--base-url",
        default=None,
        help=f"Override OpenAI-compatible base URL (default: {DEFAULT_OPENCODE_BASE_URL}).",
    )
    p_eval.add_argument(
        "--split",
        default="all",
        choices=["all", "dev", "held_out"],
        help="Filter eval cases by split.",
    )
    p_eval.add_argument("--limit", type=int, default=None, help="Run at most N cases (useful for smoke tests).")
    p_eval.add_argument("--workers", type=int, default=1, help="Parallel worker threads for eval cases.")
    p_eval.add_argument("--accounts", default=str(DEFAULT_ACCOUNTS))
    p_eval.add_argument("--cases", default=str(DEFAULT_CASES))
    p_eval.add_argument("--fail-on-error", action="store_true", help="Exit 1 if any eval or hard-gate fails.")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ratchet = sub.add_parser("ratchet", help="Compare baseline vs. candidate on the Pareto frontier.")
    p_ratchet.add_argument("--baseline", default="v1_naive")
    p_ratchet.add_argument("--candidate", default="v2_governed")
    p_ratchet.add_argument(
        "--backend",
        default="deterministic",
        choices=["deterministic", "opencode-api", "claude"],
    )
    p_ratchet.add_argument("--model", default=None, help="Shared model ID for both baseline and candidate.")
    p_ratchet.add_argument("--baseline-model", default=None, help="Optional model override for baseline.")
    p_ratchet.add_argument("--candidate-model", default=None, help="Optional model override for candidate.")
    p_ratchet.add_argument("--base-url", default=None)
    p_ratchet.add_argument("--workers", type=int, default=1, help="Parallel worker threads for eval cases.")
    p_ratchet.add_argument("--accounts", default=str(DEFAULT_ACCOUNTS))
    p_ratchet.add_argument("--cases", default=str(DEFAULT_CASES))

    p_bench = sub.add_parser(
        "benchmark",
        help="Benchmark multiple models on the same prompt and compute the Pareto frontier.",
    )
    p_bench.add_argument(
        "--version",
        default="v3_schema_grounded",
        help="Policy version to hold constant across models.",
    )
    p_bench.add_argument(
        "--backend",
        default="opencode-api",
        choices=["deterministic", "opencode-api", "claude"],
    )
    p_bench.add_argument(
        "--models",
        required=True,
        help="Comma-separated list of model IDs to benchmark.",
    )
    p_bench.add_argument("--base-url", default=None)
    p_bench.add_argument("--workers", type=int, default=1)
    p_bench.add_argument("--accounts", default=str(DEFAULT_ACCOUNTS))
    p_bench.add_argument("--cases", default=str(DEFAULT_CASES))
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_run = sub.add_parser("run", help="Execute a single governed workflow on a synthetic account.")
    p_run.add_argument(
        "--workflow",
        required=True,
        choices=["inbound_qualification", "onboarding_stall_recovery", "account_health_value_report"],
    )
    p_run.add_argument("--account", required=True)
    p_run.add_argument("--version", default="v2_governed")
    p_run.add_argument(
        "--backend",
        default="deterministic",
        choices=["deterministic", "opencode-api", "claude"],
    )
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--period", default="2026-12")
    p_run.add_argument("--accounts", default=str(DEFAULT_ACCOUNTS))

    args = parser.parse_args(argv)

    try:
        if args.command == "eval":
            backend = _build_backend(
                args.backend,
                prompt_version=args.version,
                model=args.model,
                base_url=args.base_url,
            )
            report = run_eval_suite(
                version=args.version,
                accounts_path=args.accounts,
                cases_path=args.cases,
                backend=backend,
                split=args.split,
                limit=args.limit,
                workers=args.workers,
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_eval_report(report)
            dev_ok = report.dev_cases == 0 or report.dev_pass_rate == 1.0
            ho_ok = report.held_out_cases == 0 or report.held_out_pass_rate == 1.0
            all_ok = report.hard_gate_pass_rate == 1.0 and dev_ok and ho_ok
            if args.fail_on_error and not all_ok:
                return 1
            return 0

        if args.command == "ratchet":
            base_model = args.baseline_model or args.model
            cand_model = args.candidate_model or args.model
            base_backend = _build_backend(
                args.backend,
                prompt_version=args.baseline,
                model=base_model,
                base_url=args.base_url,
            )
            cand_backend = _build_backend(
                args.backend,
                prompt_version=args.candidate,
                model=cand_model,
                base_url=args.base_url,
            )
            base_report = run_eval_suite(
                version=args.baseline,
                accounts_path=args.accounts,
                cases_path=args.cases,
                backend=base_backend,
                workers=args.workers,
            )
            cand_report = run_eval_suite(
                version=args.candidate,
                accounts_path=args.accounts,
                cases_path=args.cases,
                backend=cand_backend,
                workers=args.workers,
            )
            verdict = compare_pareto(base_report, cand_report)
            _print_eval_report(base_report)
            print()
            _print_eval_report(cand_report)
            print()
            print(f"=== Pareto Ratchet Verdict: {verdict.decision.upper()} ===")
            print(f"  {verdict.baseline_version} -> {verdict.candidate_version}: {verdict.reason}")
            print(f"  Deltas: {json.dumps(verdict.deltas)}")
            return 0 if verdict.decision in ("keep", "discard") else 1

        if args.command == "benchmark":
            model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
            if not model_ids:
                raise ValueError("--models must contain at least one non-empty model ID.")
            entries: list[BenchmarkEntry] = []
            for model_id in model_ids:
                backend = _build_backend(
                    args.backend,
                    prompt_version=args.version,
                    model=model_id,
                    base_url=args.base_url,
                )
                report = run_eval_suite(
                    version=args.version,
                    accounts_path=args.accounts,
                    cases_path=args.cases,
                    backend=backend,
                    workers=args.workers,
                )
                entries.append(BenchmarkEntry(label=model_id, model=model_id, report=report))
            rows = compute_pareto_frontier(entries)
            if args.json:
                payload = {
                    "prompt_version": args.version,
                    "results": [
                        {
                            "model": row.entry.model,
                            "status": (
                                "FAILED_GATE"
                                if not row.gate_qualified
                                else ("FRONTIER" if row.on_pareto_frontier else "DOMINATED")
                            ),
                            "gate_qualified": row.gate_qualified,
                            "on_pareto_frontier": row.on_pareto_frontier,
                            "dominated_by": row.dominated_by,
                            "report": row.entry.report.to_dict(),
                        }
                        for row in rows
                    ],
                }
                print(json.dumps(payload, indent=2))
            else:
                _print_benchmark_table(rows, prompt_version=args.version)
            return 0

        if args.command == "run":
            backend = _build_backend(
                args.backend,
                prompt_version=args.version,
                model=args.model,
                base_url=args.base_url,
            )
            crm = MockCRMStore.from_json(args.accounts)
            rollback = RollbackController()
            orch = LifecycleOrchestrator(
                crm=crm,
                backend=backend,
                approval_queue=ApprovalQueue(rollback=rollback),
                rollback=rollback,
                telemetry=TelemetryLogger(),
            )
            result = orch.run(args.workflow, args.account, period=args.period)
            output = {
                "run_id": result.run_id,
                "hard_gate_passed": result.guardrail.passed,
                "violations": [v.model_dump() for v in result.guardrail.violations],
                "approval_id": result.approval_item.approval_id if result.approval_item else None,
                "approval_sha256": result.approval_item.artifact_sha256 if result.approval_item else None,
                "proposed_action": result.draft.proposed_action.model_dump(),
                "metrics": [m.model_dump() for m in result.draft.metrics],
            }
            print(json.dumps(output, indent=2))
            return 0 if result.guardrail.passed else 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
