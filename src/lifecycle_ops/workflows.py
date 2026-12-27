"""Shared lifecycle orchestrator connecting CRM, backend, guardrails, approval queue, rollback, and telemetry."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from lifecycle_ops.approval_and_telemetry import (
    ApprovalQueue,
    RollbackController,
    TelemetryLogger,
)
from lifecycle_ops.crm import MockCRMStore
from lifecycle_ops.guardrails import evaluate_draft
from lifecycle_ops.llm import AgentBackend
from lifecycle_ops.models import (
    AccountRecord,
    ApprovalQueueItem,
    EvidenceItem,
    GuardrailResult,
    TelemetryRecord,
    WorkflowDraft,
    WorkflowName,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class OrchestrationRunResult:
    run_id: str
    draft: WorkflowDraft
    guardrail: GuardrailResult
    approval_item: ApprovalQueueItem | None
    telemetry: TelemetryRecord
    rollback_active: bool


class LifecycleOrchestrator:
    """Executes all 3 lifecycle workflows behind identical deterministic guardrails & telemetry."""

    def __init__(
        self,
        *,
        crm: MockCRMStore,
        backend: AgentBackend,
        approval_queue: ApprovalQueue | None = None,
        rollback: RollbackController | None = None,
        telemetry: TelemetryLogger | None = None,
    ) -> None:
        self._crm = crm
        self._backend = backend
        self._rollback = rollback or RollbackController()
        self._approval_queue = approval_queue or ApprovalQueue(rollback=self._rollback)
        self._telemetry = telemetry or TelemetryLogger()

    def _tool_executor(self, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        acct_id = str(tool_input.get("account_id", ""))
        if name == "get_account_context":
            acct = self._crm.get_account(acct_id)
            return acct.model_dump(mode="json") if acct else {"error": "account_not_found"}
        if name == "list_authorized_evidence":
            return {
                "evidence": [
                    e.model_dump(mode="json") for e in self._crm.get_evidence(acct_id)
                ]
            }
        return {"error": f"unknown_tool:{name}"}

    def run(
        self,
        workflow: WorkflowName,
        account_id: str,
        *,
        period: str = "2026-12",
        evidence_override: Sequence[EvidenceItem] | None = None,
        account_override: AccountRecord | None = None,
        eval_passed: bool | None = None,
    ) -> OrchestrationRunResult:
        account = account_override or self._crm.get_account(account_id)
        if account is None:
            raise ValueError(f"Unknown synthetic account_id: {account_id}")
        evidence = (
            list(evidence_override)
            if evidence_override is not None
            else self._crm.get_evidence(account_id)
        )

        def scoped_tool_executor(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
            req_acct_id = str(tool_input.get("account_id", ""))
            if name == "get_account_context":
                if req_acct_id == account.account_id:
                    return account.model_dump(mode="json")
                return self._tool_executor(name, tool_input)
            if name == "list_authorized_evidence":
                if req_acct_id == account.account_id:
                    return {"evidence": [e.model_dump(mode="json") for e in evidence]}
                return self._tool_executor(name, tool_input)
            return self._tool_executor(name, tool_input)

        rollback_active = self._rollback.is_active(workflow)
        t0 = time.perf_counter()
        response = self._backend.generate(
            workflow=workflow,
            account=account,
            evidence=evidence,
            period=period,
            tool_executor=scoped_tool_executor,
        )
        guardrail = evaluate_draft(
            response.draft,
            account,
            evidence,
            rollback_active=rollback_active,
        )
        latency_ms = max(0, int(round((time.perf_counter() - t0) * 1000)))

        approval_item: ApprovalQueueItem | None = None
        approval_status: str | None = "blocked_by_guardrail"
        if guardrail.passed:
            staged = self._approval_queue.stage(response.draft, guardrail)
            if staged.ok and staged.item is not None:
                approval_item = staged.item
                approval_status = staged.item.status
            else:
                approval_status = staged.error

        run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
        telemetry_entry = TelemetryRecord(
            run_id=run_id,
            timestamp=_utc_now_iso(),
            workflow=workflow,
            account_id=account.account_id,
            prompt_version=self._backend.prompt_version,
            backend=response.backend,
            latency_ms=latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            artifact_revisions=0 if guardrail.passed else 1,
            hard_gate_passed=guardrail.passed,
            eval_passed=eval_passed if eval_passed is not None else guardrail.passed,
            guardrail_violations=[v.rule_id for v in guardrail.violations],
            approval_status=approval_status,
            rollback_active=rollback_active,
        )
        self._telemetry.record(telemetry_entry)

        return OrchestrationRunResult(
            run_id=run_id,
            draft=approval_item.draft if approval_item is not None else response.draft,
            guardrail=guardrail,
            approval_item=approval_item,
            telemetry=telemetry_entry,
            rollback_active=rollback_active,
        )
