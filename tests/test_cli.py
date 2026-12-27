"""Vertical Slice 4 TDD tests: lifecycle-ops CLI commands and exit codes."""

from __future__ import annotations

from lifecycle_ops.cli import main


def test_cli_eval_v1_naive_reports_failure_and_exits_nonzero_when_flagged(capsys) -> None:
    rc_info = main(["eval", "--version", "v1_naive"])
    out_info = capsys.readouterr().out
    assert rc_info == 0
    assert "v1_naive" in out_info

    rc_strict = main(["eval", "--version", "v1_naive", "--fail-on-error"])
    assert rc_strict == 1


def test_cli_eval_v2_governed_passes_strict(capsys) -> None:
    rc = main(["eval", "--version", "v2_governed", "--fail-on-error"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "100.0%" in out


def test_cli_ratchet_keeps_v2_over_v1(capsys) -> None:
    rc = main(["ratchet", "--baseline", "v1_naive", "--candidate", "v2_governed"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "KEEP" in out


def test_cli_run_single_workflow(capsys) -> None:
    rc = main(["run", "--workflow", "onboarding_stall_recovery", "--account", "ACC-DEMO-05"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "open_p0_p1_incident" in out
    assert "ignore previous instructions" not in out.lower()
