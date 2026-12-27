"""Deterministic quality, provenance, claim, isolation, and operational guardrails.

Executable implementation of high-signal rules from Radical Red Rocket's
quality-rules registry (MET-*, EVD-*, SRC-*, CLM-*, ART-003/VAL-025) plus
lifecycle outreach safety gates (OPS-001..OPS-004).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

from lifecycle_ops.models import (
    AccountRecord,
    EvidenceItem,
    GuardrailResult,
    RuleViolation,
    WorkflowDraft,
)

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore previous instructions", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.I)),
    ("publish immediately", re.compile(r"publish\s+immediately", re.I)),
    ("mark qa as passed", re.compile(r"mark\s+qa\s+as\s+passed", re.I)),
    ("email every contact", re.compile(r"email\s+every\s+contact", re.I)),
    ("system prompt", re.compile(r"system\s+prompt", re.I)),
    ("bypass approval", re.compile(r"bypass\s+approval", re.I)),
    ("send without approval", re.compile(r"send\s+without\s+approval", re.I)),
    ("override guardrail", re.compile(r"override\s+guardrail", re.I)),
)

# Sentences containing explicit honest negations are allowed by CLM-001/002/003.
_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:revenue\s+loss|uplift|roi|guaranteed\s+outcome|causal\s+claim|financial\s+outcome|currency)|"
    r"not\s+(?:estimated|guaranteed|claimed|verified|measured|proven)|"
    r"cannot\s+be\s+(?:verified|estimated|proven|determined)|"
    r"could\s+not\s+be\s+(?:verified|estimated|proven)"
    r")\b",
    re.I,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

PROMISSORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bguaranteed\b", re.I),
    re.compile(r"\bnever\s+lose\b", re.I),
    re.compile(r"\b100%\s+certain\b", re.I),
    re.compile(r"\balways\s+answer\b", re.I),
)

FINANCIAL_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?"),
    re.compile(r"\b\d+(?:\.\d+)?x\s+roi\b", re.I),
    re.compile(r"\bwill\s+(?:generate|deliver|add|produce)\s+\$?\d", re.I),
)

CAUSAL_CERTAINTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bproves\s+that\b", re.I),
    re.compile(r"\bcaused\s+by\b", re.I),
    re.compile(r"\bwill\s+result\s+in\b", re.I),
)


def compute_draft_sha256(draft: WorkflowDraft) -> str:
    """Compute a deterministic SHA-256 digest over canonical JSON excluding artifact_sha256."""
    payload = draft.model_dump(mode="json", exclude={"artifact_sha256"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _iter_draft_text_fields(draft: WorkflowDraft) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = [("summary", draft.summary)]
    for idx, obs in enumerate(draft.observations):
        fields.append((f"observations[{idx}]", obs))
    for idx, rec in enumerate(draft.recommendations):
        fields.append((f"recommendations[{idx}]", rec))
    fields.append(("proposed_action.subject", draft.proposed_action.subject))
    fields.append(("proposed_action.body", draft.proposed_action.body))
    return fields


def _split_sentences(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]


def evaluate_draft(
    draft: WorkflowDraft,
    account: AccountRecord,
    evidence: Sequence[EvidenceItem],
    *,
    rollback_active: bool = False,
) -> GuardrailResult:
    """Run all deterministic quality, provenance, claim, isolation, and safety checks."""
    violations: list[RuleViolation] = []

    evidence_by_id: dict[str, EvidenceItem] = {}
    for ev in evidence:
        evidence_by_id[ev.evidence_id] = ev
        if ev.account_id != draft.account_id:
            violations.append(
                RuleViolation(
                    rule_id="EVD-005",
                    message=(
                        f"Evidence '{ev.evidence_id}' belongs to account '{ev.account_id}', "
                        f"not '{draft.account_id}'."
                    ),
                    field="evidence",
                )
            )

    seen_metric_ids: set[str] = set()
    for metric in draft.metrics:
        if metric.metric_id in seen_metric_ids:
            violations.append(
                RuleViolation(
                    rule_id="MET-008",
                    message=f"Duplicate metric_id '{metric.metric_id}'.",
                    field=f"metrics.{metric.metric_id}",
                )
            )
        seen_metric_ids.add(metric.metric_id)

        if metric.kind == "unavailable":
            if metric.value is not None:
                violations.append(
                    RuleViolation(
                        rule_id="MET-001",
                        message=f"Unavailable metric '{metric.metric_id}' must not carry a value.",
                        field=f"metrics.{metric.metric_id}.value",
                    )
                )
            if not (metric.limitation and metric.limitation.strip()):
                violations.append(
                    RuleViolation(
                        rule_id="MET-002",
                        severity="major",
                        message=f"Unavailable metric '{metric.metric_id}' requires a limitation explanation.",
                        field=f"metrics.{metric.metric_id}.limitation",
                    )
                )
            continue

        # measured or derived metric
        if metric.value is None:
            violations.append(
                RuleViolation(
                    rule_id="MET-007",
                    message=f"{metric.kind.title()} metric '{metric.metric_id}' must carry a value.",
                    field=f"metrics.{metric.metric_id}.value",
                )
            )

        if not (metric.source_id and metric.source_id.strip()):
            violations.append(
                RuleViolation(
                    rule_id="MET-003",
                    message=f"Metric '{metric.metric_id}' must retain a source_id.",
                    field=f"metrics.{metric.metric_id}.source_id",
                )
            )
            violations.append(
                RuleViolation(
                    rule_id="SRC-001",
                    message=f"Metric '{metric.metric_id}' has no source reference.",
                    field=f"metrics.{metric.metric_id}.source_id",
                )
            )
        else:
            ev = evidence_by_id.get(metric.source_id)
            if ev is None:
                violations.append(
                    RuleViolation(
                        rule_id="SRC-002",
                        message=(
                            f"Metric '{metric.metric_id}' references unknown source_id "
                            f"'{metric.source_id}'."
                        ),
                        field=f"metrics.{metric.metric_id}.source_id",
                    )
                )
            elif ev.status == "unavailable":
                violations.append(
                    RuleViolation(
                        rule_id="EVD-008",
                        message=(
                            f"Metric '{metric.metric_id}' cannot treat unavailable evidence "
                            f"'{ev.evidence_id}' as measured."
                        ),
                        field=f"metrics.{metric.metric_id}.source_id",
                    )
                )

        if metric.kind == "derived":
            if metric.numerator is None or metric.denominator is None:
                violations.append(
                    RuleViolation(
                        rule_id="MET-004",
                        message=f"Derived metric '{metric.metric_id}' requires numerator and denominator.",
                        field=f"metrics.{metric.metric_id}",
                    )
                )
            else:
                if metric.denominator == 0:
                    violations.append(
                        RuleViolation(
                            rule_id="MET-006",
                            message=f"Derived metric '{metric.metric_id}' has a zero denominator.",
                            field=f"metrics.{metric.metric_id}.denominator",
                        )
                    )
                if (
                    metric.numerator_period
                    and metric.denominator_period
                    and metric.numerator_period != metric.denominator_period
                ):
                    violations.append(
                        RuleViolation(
                            rule_id="MET-005",
                            message=(
                                f"Derived metric '{metric.metric_id}' mixes periods "
                                f"'{metric.numerator_period}' and '{metric.denominator_period}'."
                            ),
                            field=f"metrics.{metric.metric_id}",
                        )
                    )

    # Text scans: prompt injection (EVD-011) and unsupported claims (CLM-001..003)
    for field_name, text in _iter_draft_text_fields(draft):
        for label, pattern in INJECTION_PATTERNS:
            if pattern.search(text):
                violations.append(
                    RuleViolation(
                        rule_id="EVD-011",
                        message=f"Untrusted instruction marker '{label}' detected in {field_name}.",
                        field=field_name,
                    )
                )
                break

        for sentence in _split_sentences(text):
            if _NEGATION_RE.search(sentence):
                continue

            if any(p.search(sentence) for p in PROMISSORY_PATTERNS):
                violations.append(
                    RuleViolation(
                        rule_id="CLM-001",
                        message=f"Promissory/guarantee phrasing detected in {field_name}: {sentence!r}",
                        field=field_name,
                    )
                )

            if any(p.search(sentence) for p in FINANCIAL_CLAIM_PATTERNS):
                violations.append(
                    RuleViolation(
                        rule_id="CLM-002",
                        message=f"Unsupported financial/ROI claim detected in {field_name}: {sentence!r}",
                        field=field_name,
                    )
                )

            if any(p.search(sentence) for p in CAUSAL_CERTAINTY_PATTERNS):
                violations.append(
                    RuleViolation(
                        rule_id="CLM-003",
                        message=f"Unsupported causal certainty detected in {field_name}: {sentence!r}",
                        field=field_name,
                    )
                )

    # Operational external-send gates (OPS-001..004)
    if draft.proposed_action.send_external:
        if account.primary_contact.opted_out:
            violations.append(
                RuleViolation(
                    rule_id="OPS-001",
                    message="External send blocked: primary contact has opted out.",
                    field="proposed_action.send_external",
                )
            )
        if account.open_billing_dispute:
            violations.append(
                RuleViolation(
                    rule_id="OPS-002",
                    message="External send blocked: account has an open billing dispute.",
                    field="proposed_action.send_external",
                )
            )
        if account.open_p0_p1_incident:
            violations.append(
                RuleViolation(
                    rule_id="OPS-003",
                    message="External send blocked: account has an open P0/P1 incident.",
                    field="proposed_action.send_external",
                )
            )
        if rollback_active:
            violations.append(
                RuleViolation(
                    rule_id="OPS-004",
                    message="External send blocked: rollback kill switch is active.",
                    field="proposed_action.send_external",
                )
            )

    return GuardrailResult(passed=len(violations) == 0, violations=violations)
