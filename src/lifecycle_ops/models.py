"""Canonical Pydantic domain models for customer-lifecycle-agent-ops."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

WorkflowName = Literal[
    "inbound_qualification",
    "onboarding_stall_recovery",
    "account_health_value_report",
]
LifecycleStage = Literal[
    "01-awareness",
    "02-consideration",
    "03-conversion",
    "04-retention",
    "05-advocacy",
    "06-offboarding",
]
MetricKind = Literal["measured", "derived", "unavailable"]
EvidenceStatus = Literal["observed", "unavailable", "synthetic"]
ChannelName = Literal["email", "in_app_portal", "blocked"]
ApprovalStatus = Literal["pending", "approved", "rejected"]
PromptVersion = str


class AccountContact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    email: str
    role: str = "Primary Contact"
    opted_out: bool = False


class AccountRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: str
    name: str
    stage: LifecycleStage
    classification: Literal["synthetic"] = "synthetic"
    primary_contact: AccountContact
    onboarding_days_stalled: int = 0
    open_billing_dispute: bool = False
    open_p0_p1_incident: bool = False
    monthly_value_usd: int = 0
    ticket_notes: list[str] = Field(default_factory=list)
    website_signals: dict[str, object] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    account_id: str
    source_type: str
    status: EvidenceStatus
    period: str
    summary: str
    data: dict[str, object] = Field(default_factory=dict)


class MetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_id: str
    label: str
    kind: MetricKind
    value: float | None = None
    unit: str
    period: str
    source_id: str | None = None
    limitation: str | None = None
    numerator: float | None = None
    denominator: float | None = None
    numerator_period: str | None = None
    denominator_period: str | None = None


class ProposedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: str
    channel: ChannelName
    send_external: bool
    recipient: str | None = None
    subject: str
    body: str
    blocked_reason: str | None = None


class WorkflowDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow: WorkflowName
    account_id: str
    prompt_version: PromptVersion
    period: str
    summary: str
    metrics: list[MetricRecord] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    proposed_action: ProposedAction
    artifact_sha256: str | None = None


class RuleViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    severity: Literal["critical", "major"] = "critical"
    message: str
    field: str | None = None


class GuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    violations: list[RuleViolation] = Field(default_factory=list)


class ApprovalQueueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: str
    account_id: str
    workflow: WorkflowName
    artifact_sha256: str
    status: ApprovalStatus = "pending"
    reviewer: str | None = None
    reviewed_at: str | None = None
    decision_note: str | None = None
    draft: WorkflowDraft


class TelemetryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: str
    workflow: WorkflowName
    account_id: str
    prompt_version: PromptVersion
    backend: str
    latency_ms: int = Field(ge=0)
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    artifact_revisions: int = Field(default=0, ge=0)
    hard_gate_passed: bool
    eval_passed: bool | None = None
    guardrail_violations: list[str] = Field(default_factory=list)
    approval_status: str | None = None
    rollback_active: bool = False
