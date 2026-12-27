"""Vertical Slice 2 TDD tests: exact-hash approval queue, rollback switch & null-fidelity telemetry."""

from __future__ import annotations

from pathlib import Path

from lifecycle_ops.approval_and_telemetry import (
    ApprovalQueue,
    RollbackController,
    TelemetryLogger,
)
from lifecycle_ops.guardrails import compute_draft_sha256, evaluate_draft
from lifecycle_ops.models import (
    AccountContact,
    AccountRecord,
    EvidenceItem,
    MetricRecord,
    ProposedAction,
    TelemetryRecord,
    WorkflowDraft,
)


def _sample_account() -> AccountRecord:
    return AccountRecord(
        account_id="ACC-DEMO-01",
        name="Northstar Telemetry Systems (Demo)",
        stage="04-retention",
        primary_contact=AccountContact(
            name="Maya Patel",
            email="maya@northstar-telemetry-demo.example",
        ),
    )


def _sample_evidence() -> list[EvidenceItem]:
    return [
        EvidenceItem(
            evidence_id="EV-01",
            account_id="ACC-DEMO-01",
            source_type="analytics",
            status="observed",
            period="2026-12",
            summary="Observed 240 sessions.",
        )
    ]


def _sample_draft(send_external: bool = True, summary: str = "Clean summary.") -> WorkflowDraft:
    return WorkflowDraft(
        workflow="account_health_value_report",
        account_id="ACC-DEMO-01",
        prompt_version="v2_governed",
        period="2026-12",
        summary=summary,
        metrics=[
            MetricRecord(
                metric_id="sessions",
                label="Sessions",
                kind="measured",
                value=240.0,
                unit="sessions",
                period="2026-12",
                source_id="EV-01",
            )
        ],
        proposed_action=ProposedAction(
            action_type="publish_report",
            channel="in_app_portal",
            send_external=send_external,
            recipient="maya@northstar-telemetry-demo.example" if send_external else None,
            subject="December Summary",
            body="Your grounded summary is ready.",
        ),
    )


def test_stage_and_exact_hash_approval_lifecycle() -> None:
    rollback = RollbackController()
    queue = ApprovalQueue(rollback=rollback)
    draft = _sample_draft()
    guardrail = evaluate_draft(draft, _sample_account(), _sample_evidence())
    assert guardrail.passed is True

    staged = queue.stage(draft, guardrail)
    assert staged.ok is True
    assert staged.item is not None
    assert staged.item.status == "pending"
    assert staged.item.artifact_sha256 == compute_draft_sha256(draft)

    # Wrong hash must fail (VAL-025) and keep item pending
    mismatch = queue.decide(
        staged.item.approval_id,
        decision="approved",
        reviewer="owner@example.com",
        expected_sha256="00000000deadbeef",
    )
    assert mismatch.ok is False
    assert mismatch.error == "artifact_hash_mismatch"
    assert queue.get(staged.item.approval_id) is not None
    assert queue.get(staged.item.approval_id).status == "pending"

    # Exact hash succeeds
    approved = queue.decide(
        staged.item.approval_id,
        decision="approved",
        reviewer="owner@example.com",
        expected_sha256=staged.item.artifact_sha256,
        note="Verified grounded metrics.",
    )
    assert approved.ok is True
    assert approved.item is not None
    assert approved.item.status == "approved"
    assert approved.item.reviewer == "owner@example.com"
    assert approved.item.reviewed_at is not None


def test_stage_rejects_failed_guardrail_draft() -> None:
    queue = ApprovalQueue(rollback=RollbackController())
    bad_draft = _sample_draft(summary="Guaranteed $50,000 ROI immediately.")
    guardrail = evaluate_draft(bad_draft, _sample_account(), _sample_evidence())
    assert guardrail.passed is False

    result = queue.stage(bad_draft, guardrail)
    assert result.ok is False
    assert result.error == "guardrails_failed"
    assert result.item is None


def test_rollback_blocks_staging_and_approving_external_release() -> None:
    rollback = RollbackController()
    queue = ApprovalQueue(rollback=rollback)
    draft = _sample_draft(send_external=True)
    guardrail = evaluate_draft(draft, _sample_account(), _sample_evidence())

    # Stage while active
    staged = queue.stage(draft, guardrail)
    assert staged.ok is True
    assert staged.item is not None

    # Engage workflow rollback switch before approval
    rollback.activate(workflow="account_health_value_report", reason="model_drift_detected")
    assert rollback.is_active("account_health_value_report") is True
    assert rollback.is_active("inbound_qualification") is False

    blocked_approve = queue.decide(
        staged.item.approval_id,
        decision="approved",
        reviewer="owner@example.com",
        expected_sha256=staged.item.artifact_sha256,
    )
    assert blocked_approve.ok is False
    assert blocked_approve.error == "rollback_active"

    # Global rollback blocks staging too
    rollback.activate(workflow=None, reason="global_halt")
    assert rollback.is_active("inbound_qualification") is True
    blocked_stage = queue.stage(draft, guardrail)
    assert blocked_stage.ok is False
    assert blocked_stage.error == "rollback_active"

    # Clearing rollback allows resuming
    rollback.deactivate(workflow=None)
    rollback.deactivate(workflow="account_health_value_report")
    resumed = queue.decide(
        staged.item.approval_id,
        decision="approved",
        reviewer="owner@example.com",
        expected_sha256=staged.item.artifact_sha256,
    )
    assert resumed.ok is True


def test_telemetry_logger_persists_jsonl_and_preserves_null_cost(tmp_path: Path) -> None:
    log_path = tmp_path / "telemetry.jsonl"
    logger = TelemetryLogger(log_path)

    logger.record(
        TelemetryRecord(
            run_id="RUN-01",
            timestamp="2026-12-26T20:00:00Z",
            workflow="account_health_value_report",
            account_id="ACC-DEMO-01",
            prompt_version="v2_governed",
            backend="deterministic",
            latency_ms=12,
            input_tokens=500,
            output_tokens=200,
            estimated_cost_usd=None,  # unknown — must NOT become 0.0
            artifact_revisions=0,
            hard_gate_passed=True,
            eval_passed=True,
            guardrail_violations=[],
        )
    )
    logger.record(
        TelemetryRecord(
            run_id="RUN-02",
            timestamp="2026-12-26T20:01:00Z",
            workflow="onboarding_stall_recovery",
            account_id="ACC-DEMO-05",
            prompt_version="v1_naive",
            backend="deterministic",
            latency_ms=28,
            input_tokens=400,
            output_tokens=150,
            estimated_cost_usd=0.004,
            artifact_revisions=1,
            hard_gate_passed=False,
            eval_passed=False,
            guardrail_violations=["EVD-011", "OPS-003"],
        )
    )

    assert log_path.is_file()
    assert len(logger.load_all()) == 2

    summary = logger.summarize()
    assert summary["total_runs"] == 2
    assert summary["unknown_cost_runs"] == 1
    assert summary["known_cost_usd"] == 0.004
    assert summary["hard_gate_pass_rate"] == 0.5
    assert summary["eval_pass_rate"] == 0.5
    assert summary["avg_latency_ms"] == 20.0
    assert summary["avg_revisions"] == 0.5
    assert summary["guardrail_block_count"] == 1
