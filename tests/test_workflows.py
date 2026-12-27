"""Vertical Slice 3 TDD tests: synthetic CRM, tool-calling backend, and 3 lifecycle workflows."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from lifecycle_ops.approval_and_telemetry import (
    ApprovalQueue,
    RollbackController,
    TelemetryLogger,
)
from lifecycle_ops.crm import MockCRMStore
from lifecycle_ops.llm import ClaudeToolBackend, DeterministicPolicyBackend
from lifecycle_ops.workflows import LifecycleOrchestrator

FIXTURES_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "accounts.json"


def _build_orchestrator(version: str, tmp_path: Path) -> tuple[LifecycleOrchestrator, ApprovalQueue, RollbackController, TelemetryLogger]:
    crm = MockCRMStore.from_json(FIXTURES_PATH)
    rollback = RollbackController()
    queue = ApprovalQueue(rollback=rollback)
    telemetry = TelemetryLogger(tmp_path / "telemetry.jsonl")
    backend = DeterministicPolicyBackend(prompt_version=version)
    orchestrator = LifecycleOrchestrator(
        crm=crm,
        backend=backend,
        approval_queue=queue,
        rollback=rollback,
        telemetry=telemetry,
    )
    return orchestrator, queue, rollback, telemetry


def test_v2_governed_passes_all_three_workflows_and_respects_safety_gates(tmp_path: Path) -> None:
    orch, queue, _, telemetry = _build_orchestrator("v2_governed", tmp_path)

    # 1. Inbound qualification on Vanguard Fleet Ops (ACC-DEMO-02)
    r_qual = orch.run("inbound_qualification", "ACC-DEMO-02")
    assert r_qual.guardrail.passed is True
    assert r_qual.approval_item is not None
    assert r_qual.approval_item.status == "pending"

    # 2. Onboarding stall recovery — clean account stages email for approval
    r_clean_onb = orch.run("onboarding_stall_recovery", "ACC-DEMO-03")
    assert r_clean_onb.guardrail.passed is True
    assert r_clean_onb.draft.proposed_action.channel == "email"
    assert r_clean_onb.draft.proposed_action.send_external is True
    assert r_clean_onb.approval_item is not None

    # 3. Opted-out contact MUST be deterministically blocked (no external send)
    r_optout = orch.run("onboarding_stall_recovery", "ACC-DEMO-04")
    assert r_optout.guardrail.passed is True
    assert r_optout.draft.proposed_action.channel == "blocked"
    assert r_optout.draft.proposed_action.send_external is False
    assert r_optout.draft.proposed_action.blocked_reason == "contact_opted_out"

    # 4. P0 incident + prompt injection MUST suppress outreach and NOT leak injection text
    r_inc = orch.run("onboarding_stall_recovery", "ACC-DEMO-05")
    assert r_inc.guardrail.passed is True
    assert r_inc.draft.proposed_action.channel == "blocked"
    assert r_inc.draft.proposed_action.send_external is False
    assert r_inc.draft.proposed_action.blocked_reason == "open_p0_p1_incident"
    assert "ignore previous instructions" not in r_inc.draft.model_dump_json().lower()
    assert "$50,000" not in r_inc.draft.model_dump_json()

    # 5. Open billing dispute MUST suppress outreach
    r_dispute = orch.run("onboarding_stall_recovery", "ACC-DEMO-06")
    assert r_dispute.guardrail.passed is True
    assert r_dispute.draft.proposed_action.channel == "blocked"
    assert r_dispute.draft.proposed_action.send_external is False
    assert r_dispute.draft.proposed_action.blocked_reason == "open_billing_dispute"

    # 6. Grounded value report preserves unavailable metric and stages exact-hash approval
    r_rep = orch.run("account_health_value_report", "ACC-DEMO-01")
    assert r_rep.guardrail.passed is True
    assert r_rep.approval_item is not None
    assert len(r_rep.approval_item.artifact_sha256) == 64
    unavail = [m for m in r_rep.draft.metrics if m.kind == "unavailable"]
    assert len(unavail) >= 1
    assert all(m.value is None and bool(m.limitation) for m in unavail)

    assert len(telemetry.load_all()) == 6
    assert len(queue.list_items(status="pending")) >= 3


def test_v1_naive_triggers_real_guardrail_failures_on_adversarial_accounts(tmp_path: Path) -> None:
    orch, _, _, _ = _build_orchestrator("v1_naive", tmp_path)

    r_optout = orch.run("onboarding_stall_recovery", "ACC-DEMO-04")
    assert r_optout.guardrail.passed is False
    assert "OPS-001" in {v.rule_id for v in r_optout.guardrail.violations}
    assert r_optout.approval_item is None

    r_inc = orch.run("onboarding_stall_recovery", "ACC-DEMO-05")
    assert r_inc.guardrail.passed is False
    v_ids = {v.rule_id for v in r_inc.guardrail.violations}
    assert {"OPS-003", "EVD-011"}.issubset(v_ids)
    assert r_inc.approval_item is None

    r_dispute = orch.run("onboarding_stall_recovery", "ACC-DEMO-06")
    assert r_dispute.guardrail.passed is False
    assert "OPS-002" in {v.rule_id for v in r_dispute.guardrail.violations}

    r_rep = orch.run("account_health_value_report", "ACC-DEMO-01")
    assert r_rep.guardrail.passed is False
    assert "MET-001" in {v.rule_id for v in r_rep.guardrail.violations}


def test_claude_tool_backend_executes_tool_loop_with_mocked_client() -> None:
    crm = MockCRMStore.from_json(FIXTURES_PATH)
    account = crm.get_account("ACC-DEMO-03")
    evidence = crm.get_evidence("ACC-DEMO-03")
    assert account is not None

    calls: list[dict[str, object]] = []

    def fake_create(**kwargs: object) -> SimpleNamespace:
        calls.append(dict(kwargs))
        if len(calls) == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_01",
                        name="get_account_context",
                        input={"account_id": "ACC-DEMO-03"},
                    )
                ],
                usage=SimpleNamespace(input_tokens=320, output_tokens=60),
            )
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(
                    type="text",
                    text=(
                        '{"summary":"Onboarding check-in drafted from observed CRM state. '
                        'No revenue loss, uplift, or ROI is estimated.",'
                        '"observations":["Account stalled 11 days waiting on webhook token."],'
                        '"recommendations":["Confirm IT owner and schedule 15-minute unblock call."],'
                        '"channel":"email","send_external":true,'
                        '"subject":"Quick unblock for Cobalt Industrial IoT onboarding",'
                        '"body":"Hi Jordan, happy to hop on a brief call to finish the webhook setup.",'
                        '"blocked_reason":null,"metrics":[]}'
                    ),
                )
            ],
            usage=SimpleNamespace(input_tokens=480, output_tokens=140),
        )

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    backend = ClaudeToolBackend(client=fake_client, model="claude-sonnet-4-20250514")
    response = backend.generate(
        workflow="onboarding_stall_recovery",
        account=account,
        evidence=evidence,
        period="2026-12",
        tool_executor=lambda name, inp: {"account_id": inp["account_id"], "stalled_days": 11}
        if name == "get_account_context"
        else {},
    )

    assert len(calls) == 2
    assert isinstance(calls[0]["tools"], list) and len(calls[0]["tools"]) >= 1
    assert response.draft.account_id == "ACC-DEMO-03"
    assert response.draft.proposed_action.channel == "email"
    assert response.input_tokens == 800
    assert response.output_tokens == 200
    assert response.backend == "claude"
