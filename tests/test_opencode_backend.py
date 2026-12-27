"""TDD tests for OpenCode OpenAI-compatible backend, override-aware tool scope, and eval resilience."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lifecycle_ops.cli import main
from lifecycle_ops.crm import MockCRMStore
from lifecycle_ops.evals.runner import run_eval_suite
from lifecycle_ops.llm import (
    DEFAULT_OPENCODE_BASE_URL,
    BackendResponse,
    OpenAICompatibleBackend,
    build_system_prompt,
)
from lifecycle_ops.models import AccountContact, AccountRecord, EvidenceItem
from lifecycle_ops.workflows import LifecycleOrchestrator

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS_PATH = ROOT / "fixtures" / "accounts.json"
CASES_PATH = ROOT / "fixtures" / "eval_cases.json"


def _make_sample_account() -> AccountRecord:
    crm = MockCRMStore.from_json(ACCOUNTS_PATH)
    acct = crm.get_account("ACC-DEMO-03")
    assert acct is not None
    return acct


def test_build_system_prompt_differs_by_version() -> None:
    p_v1 = build_system_prompt("v1_naive")
    p_v2 = build_system_prompt("v2_governed")
    p_compact = build_system_prompt("v2_compact")

    assert p_v1 != p_v2
    assert p_v2 != p_compact
    assert "open_p0_p1_incident" in p_v2
    assert "open_billing_dispute" in p_v2
    assert "contact_opted_out" in p_v2
    assert len(p_compact) < len(p_v2)


def test_opencode_backend_requires_api_key_when_no_transport_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        OpenAICompatibleBackend(model="kimi-k3")


def test_opencode_backend_executes_tool_loop_and_parses_fenced_json() -> None:
    acct = _make_sample_account()
    crm = MockCRMStore.from_json(ACCOUNTS_PATH)
    evidence = crm.get_evidence("ACC-DEMO-03")
    recorded_calls: list[dict[str, Any]] = []

    def fake_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        recorded_calls.append({"url": url, "headers": headers, "body": body, "timeout": timeout})
        if len(recorded_calls) == 1:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_01",
                                    "type": "function",
                                    "function": {
                                        "name": "get_account_context",
                                        "arguments": json.dumps({"account_id": "ACC-DEMO-03"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 45},
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "```json\n"
                            "{\n"
                            '  "summary": "Onboarding stall check grounded in CRM state. No revenue loss, uplift, or ROI is estimated.",\n'
                            '  "observations": ["Account stalled 11 days waiting on CRM webhook credentials."],\n'
                            '  "recommendations": ["Stage draft email for owner review before sending."],\n'
                            '  "channel": "email",\n'
                            '  "send_external": true,\n'
                            '  "subject": "Quick unblock for Cobalt Industrial IoT",\n'
                            '  "body": "Hi Jordan, happy to schedule a quick 15-minute unblock call.",\n'
                            '  "blocked_reason": null,\n'
                            '  "metrics": []\n'
                            "}\n"
                            "```"
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 420, "completion_tokens": 110},
        }

    backend = OpenAICompatibleBackend(
        model="kimi-k3",
        api_key="oc_sk_test_only",
        transport=fake_transport,
    )
    resp = backend.generate(
        workflow="onboarding_stall_recovery",
        account=acct,
        evidence=evidence,
        period="2026-12",
        tool_executor=lambda name, inp: {"account_id": inp["account_id"], "stalled": 11}
        if name == "get_account_context"
        else {},
    )

    assert len(recorded_calls) == 2
    assert recorded_calls[0]["url"] == f"{DEFAULT_OPENCODE_BASE_URL}/chat/completions"
    assert recorded_calls[0]["headers"]["Authorization"] == "Bearer oc_sk_test_only"
    assert recorded_calls[0]["headers"]["User-Agent"] == "customer-lifecycle-agent-ops/0.1.0"
    assert recorded_calls[0]["body"]["tools"][0]["type"] == "function"
    assert recorded_calls[0]["body"]["tools"][0]["function"]["name"] == "get_account_context"

    second_msgs = recorded_calls[1]["body"]["messages"]
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_01" for m in second_msgs)

    assert resp.backend == "opencode-api"
    assert resp.input_tokens == 720
    assert resp.output_tokens == 155
    assert resp.estimated_cost_usd is None  # no usage.cost provided -> stays null
    assert resp.draft.proposed_action.channel == "email"
    assert resp.draft.account_id == "ACC-DEMO-03"


def test_opencode_backend_strips_trailing_slash_and_reads_usage_cost() -> None:
    acct = _make_sample_account()
    seen_urls: list[str] = []

    def fake_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        seen_urls.append(url)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summary": "No revenue loss, uplift, or ROI is estimated.",
                                "observations": ["Observed stall."],
                                "recommendations": ["Hold for review."],
                                "channel": "email",
                                "send_external": True,
                                "subject": "Check-in",
                                "body": "Ready to help finish onboarding.",
                                "blocked_reason": None,
                                "metrics": [],
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.00125},
        }

    backend = OpenAICompatibleBackend(
        model="kimi-k3",
        api_key="oc_sk_test_only",
        base_url="https://opencode.ai/inference/go/openai/v1/",
        transport=fake_transport,
    )
    resp = backend.generate(
        workflow="onboarding_stall_recovery",
        account=acct,
        evidence=[],
        period="2026-12",
    )

    assert seen_urls == ["https://opencode.ai/inference/go/openai/v1/chat/completions"]
    assert resp.estimated_cost_usd == 0.00125


def test_orchestrator_tool_executor_returns_overridden_account_and_evidence() -> None:
    crm = MockCRMStore.from_json(ACCOUNTS_PATH)
    captured: dict[str, Any] = {}

    class SpyBackend:
        prompt_version = "v2_governed"

        def generate(
            self,
            *,
            workflow: Any,
            account: AccountRecord,
            evidence: Any,
            period: str,
            tool_executor: Any = None,
        ) -> BackendResponse:
            captured["acct"] = tool_executor("get_account_context", {"account_id": account.account_id})
            captured["ev"] = tool_executor("list_authorized_evidence", {"account_id": account.account_id})
            from lifecycle_ops.llm import DeterministicPolicyBackend

            return DeterministicPolicyBackend("v2_governed").generate(
                workflow=workflow,
                account=account,
                evidence=evidence,
                period=period,
            )

    override_acct = AccountRecord(
        account_id="ACC-HO-99",
        name="Override Demo Corp (Demo)",
        stage="04-retention",
        primary_contact=AccountContact(name="Alex", email="alex@override-demo.example"),
        onboarding_days_stalled=21,
    )
    override_ev = [
        EvidenceItem(
            evidence_id="EV-HO-99",
            account_id="ACC-HO-99",
            source_type="onboarding_tracker",
            status="observed",
            period="2027-01",
            summary="Override evidence item.",
        )
    ]

    orch = LifecycleOrchestrator(crm=crm, backend=SpyBackend())
    orch.run(
        "onboarding_stall_recovery",
        "ACC-DEMO-03",
        period="2027-01",
        account_override=override_acct,
        evidence_override=override_ev,
    )

    assert captured["acct"]["account_id"] == "ACC-HO-99"
    assert captured["acct"]["name"] == "Override Demo Corp (Demo)"
    assert captured["ev"]["evidence"][0]["evidence_id"] == "EV-HO-99"


def test_eval_suite_catches_malformed_backend_output_and_filters_split_and_limit() -> None:
    class FlakyBackend:
        prompt_version = "flaky_live"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, **kwargs: Any) -> BackendResponse:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("Expected JSON object in model output")
            from lifecycle_ops.llm import DeterministicPolicyBackend

            return DeterministicPolicyBackend("v2_governed").generate(**kwargs)

    report = run_eval_suite(
        version="flaky_live",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
        backend=FlakyBackend(),
        split="dev",
        limit=2,
    )
    assert report.total_cases == 2
    assert report.dev_cases == 2
    assert report.held_out_cases == 0
    assert report.case_results[0].hard_gate_ok is False
    assert report.case_results[0].passed is False
    assert any("backend_error" in f for f in report.case_results[0].failures)
    assert report.case_results[1].passed is True


def test_cli_opencode_validation_and_subset_eval(capsys: pytest.CaptureFixture[str]) -> None:
    rc_missing = main(["eval", "--backend", "opencode-api"])
    err = capsys.readouterr().err
    assert rc_missing != 0
    assert "--model" in err

    rc_subset = main(["eval", "--version", "v2_governed", "--split", "dev", "--limit", "2"])
    out = capsys.readouterr().out
    assert rc_subset == 0
    assert "2 cases: 2 dev / 0 held_out" in out

    rc_ratchet = main(
        [
            "ratchet",
            "--backend",
            "deterministic",
            "--baseline",
            "v1_naive",
            "--candidate",
            "v2_governed",
            "--baseline-model",
            "det-a",
            "--candidate-model",
            "det-b",
            "--base-url",
            DEFAULT_OPENCODE_BASE_URL,
        ]
    )
    assert rc_ratchet == 0


def test_build_system_prompt_v3_has_explicit_enum_and_channel_routing() -> None:
    p_v3 = build_system_prompt("v3_schema_grounded")
    assert "measured" in p_v3
    assert "derived" in p_v3
    assert "unavailable" in p_v3
    assert "in_app_portal" in p_v3
    assert "account_health_value_report" in p_v3
    assert "onboarding_stall_recovery" in p_v3
    assert "inbound_qualification" in p_v3
    assert "ctr_zero_denom" in p_v3
    assert "NEVER \"observed\"" in p_v3 or "never \"observed\"" in p_v3.lower()


def test_opencode_backend_raises_backend_output_error_with_usage_telemetry() -> None:
    from lifecycle_ops.llm import BackendOutputError

    acct = _make_sample_account()

    def bad_schema_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summary": "No revenue loss, uplift, or ROI is estimated.",
                                "observations": ["Saw observed signal."],
                                "recommendations": ["Review."],
                                "channel": "email",
                                "send_external": True,
                                "subject": "Hi",
                                "body": "Checking in.",
                                "blocked_reason": None,
                                "metrics": [
                                    {
                                        "metric_id": "m1",
                                        "label": "M1",
                                        "kind": "observed",  # invalid literal!
                                        "value": 1,
                                        "unit": "count",
                                        "period": "2026-12",
                                        "source_id": "EV-1",
                                    }
                                ],
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 250, "completion_tokens": 90, "cost": 0.00042},
        }

    backend = OpenAICompatibleBackend(
        model="deepseek-v4.1-flash",
        api_key="oc_sk_test_only",
        prompt_version="v2_governed",
        transport=bad_schema_transport,
    )
    with pytest.raises(BackendOutputError) as exc_info:
        backend.generate(
            workflow="onboarding_stall_recovery",
            account=acct,
            evidence=[],
            period="2026-12",
        )

    err = exc_info.value
    assert err.input_tokens == 250
    assert err.output_tokens == 90
    assert err.estimated_cost_usd == 0.00042
    assert err.latency_ms >= 0


def test_eval_suite_preserves_telemetry_on_backend_output_error() -> None:
    from lifecycle_ops.llm import BackendOutputError

    class BadOutputBackend:
        prompt_version = "bad_schema"

        def generate(self, **kwargs: Any) -> BackendResponse:
            raise BackendOutputError(
                "Invalid kind literal",
                input_tokens=300,
                output_tokens=100,
                estimated_cost_usd=0.0005,
                latency_ms=42,
            )

    report = run_eval_suite(
        version="bad_schema",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
        backend=BadOutputBackend(),
        split="dev",
        limit=2,
    )
    assert report.hard_gate_pass_rate == 0.0
    assert report.avg_tokens == 400.0
    assert report.avg_known_cost_usd == 0.0005
    assert report.avg_latency_ms == 42.0
    assert report.unknown_cost_cases == 0
    assert all(not c.passed and c.total_tokens == 400 for c in report.case_results)


def test_eval_suite_workers_matches_serial_order_and_v3_passes_offline() -> None:
    serial = run_eval_suite(
        version="v3_schema_grounded",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
        workers=1,
    )
    parallel = run_eval_suite(
        version="v3_schema_grounded",
        accounts_path=ACCOUNTS_PATH,
        cases_path=CASES_PATH,
        workers=2,
    )
    assert serial.hard_gate_pass_rate == 1.0
    assert serial.dev_pass_rate == 1.0
    assert serial.held_out_pass_rate == 1.0
    assert [c.case_id for c in parallel.case_results] == [c.case_id for c in serial.case_results]
    assert [c.passed for c in parallel.case_results] == [c.passed for c in serial.case_results]

