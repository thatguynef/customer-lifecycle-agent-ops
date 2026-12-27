"""Exact-hash human approval queue (VAL-025), rollback switch, and null-fidelity telemetry."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from lifecycle_ops.guardrails import compute_draft_sha256
from lifecycle_ops.models import (
    ApprovalQueueItem,
    GuardrailResult,
    TelemetryRecord,
    WorkflowDraft,
    WorkflowName,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class RollbackController:
    """Instant kill switch scoped globally or to an individual workflow."""

    def __init__(self) -> None:
        self._global_reason: str | None = None
        self._workflow_reasons: dict[WorkflowName, str] = {}

    def activate(self, *, workflow: WorkflowName | None = None, reason: str) -> None:
        if workflow is None:
            self._global_reason = reason
        else:
            self._workflow_reasons[workflow] = reason

    def deactivate(self, *, workflow: WorkflowName | None = None) -> None:
        if workflow is None:
            self._global_reason = None
        else:
            self._workflow_reasons.pop(workflow, None)

    def is_active(self, workflow: WorkflowName | None = None) -> bool:
        return self._global_reason is not None or (
            workflow is not None and workflow in self._workflow_reasons
        )

    def active_reason(self, workflow: WorkflowName | None = None) -> str | None:
        if self._global_reason is not None:
            return self._global_reason
        if workflow is not None:
            return self._workflow_reasons.get(workflow)
        return None


@dataclass(frozen=True)
class ApprovalActionResult:
    ok: bool
    item: ApprovalQueueItem | None = None
    error: str | None = None


class ApprovalQueue:
    """Human-in-the-loop release queue enforcing exact SHA-256 verification."""

    def __init__(self, rollback: RollbackController | None = None) -> None:
        self._rollback = rollback or RollbackController()
        self._items: dict[str, ApprovalQueueItem] = {}

    def stage(self, draft: WorkflowDraft, guardrail: GuardrailResult) -> ApprovalActionResult:
        if not guardrail.passed:
            return ApprovalActionResult(ok=False, error="guardrails_failed")

        if draft.proposed_action.send_external and self._rollback.is_active(draft.workflow):
            return ApprovalActionResult(ok=False, error="rollback_active")

        digest = compute_draft_sha256(draft)
        sealed_draft = draft.model_copy(update={"artifact_sha256": digest})
        approval_id = f"APR-{uuid.uuid4().hex[:8].upper()}"
        item = ApprovalQueueItem(
            approval_id=approval_id,
            account_id=draft.account_id,
            workflow=draft.workflow,
            artifact_sha256=digest,
            status="pending",
            draft=sealed_draft,
        )
        self._items[approval_id] = item
        return ApprovalActionResult(ok=True, item=item)

    def get(self, approval_id: str) -> ApprovalQueueItem | None:
        return self._items.get(approval_id)

    def list_items(self, *, status: str | None = None) -> list[ApprovalQueueItem]:
        items = list(self._items.values())
        if status is not None:
            items = [i for i in items if i.status == status]
        return items

    def decide(
        self,
        approval_id: str,
        *,
        decision: Literal["approved", "rejected"],
        reviewer: str,
        expected_sha256: str,
        note: str | None = None,
    ) -> ApprovalActionResult:
        item = self._items.get(approval_id)
        if item is None:
            return ApprovalActionResult(ok=False, error="approval_not_found")

        if item.status != "pending":
            return ApprovalActionResult(ok=False, item=item, error="already_decided")

        if item.artifact_sha256 != expected_sha256:
            return ApprovalActionResult(ok=False, item=item, error="artifact_hash_mismatch")

        if (
            decision == "approved"
            and item.draft.proposed_action.send_external
            and self._rollback.is_active(item.workflow)
        ):
            return ApprovalActionResult(ok=False, item=item, error="rollback_active")

        updated = item.model_copy(
            update={
                "status": decision,
                "reviewer": reviewer,
                "reviewed_at": _utc_now_iso(),
                "decision_note": note,
            }
        )
        self._items[approval_id] = updated
        return ApprovalActionResult(ok=True, item=updated)


class TelemetryLogger:
    """Append-only JSONL telemetry logger that preserves null (unknown) cost fidelity."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._records: list[TelemetryRecord] = []

    def record(self, entry: TelemetryRecord) -> TelemetryRecord:
        self._records.append(entry)
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.model_dump(mode="json"), sort_keys=True) + "\n")
        return entry

    def load_all(self) -> list[TelemetryRecord]:
        if self._path is not None and self._path.is_file():
            rows: list[TelemetryRecord] = []
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(TelemetryRecord.model_validate_json(line))
            return rows
        return list(self._records)

    def summarize(self) -> dict[str, object]:
        rows = self.load_all()
        total = len(rows)
        if total == 0:
            return {
                "total_runs": 0,
                "hard_gate_pass_rate": None,
                "eval_pass_rate": None,
                "known_cost_usd": 0.0,
                "unknown_cost_runs": 0,
                "avg_latency_ms": None,
                "avg_revisions": None,
                "guardrail_block_count": 0,
            }

        hard_passed = sum(1 for r in rows if r.hard_gate_passed)
        eval_rows = [r for r in rows if r.eval_passed is not None]
        eval_rate = (
            round(sum(1 for r in eval_rows if r.eval_passed) / len(eval_rows), 4)
            if eval_rows
            else None
        )
        known_cost = sum(r.estimated_cost_usd for r in rows if r.estimated_cost_usd is not None)
        unknown_cost_runs = sum(1 for r in rows if r.estimated_cost_usd is None)
        avg_latency = round(sum(r.latency_ms for r in rows) / total, 2)
        avg_revisions = round(sum(r.artifact_revisions for r in rows) / total, 2)
        guardrail_blocks = sum(1 for r in rows if not r.hard_gate_passed)

        return {
            "total_runs": total,
            "hard_gate_pass_rate": round(hard_passed / total, 4),
            "eval_pass_rate": eval_rate,
            "known_cost_usd": round(known_cost, 6),
            "unknown_cost_runs": unknown_cost_runs,
            "avg_latency_ms": avg_latency,
            "avg_revisions": avg_revisions,
            "guardrail_block_count": guardrail_blocks,
        }
