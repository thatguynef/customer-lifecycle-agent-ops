"""Synthetic CRM and evidence adapter backed by local JSON fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from lifecycle_ops.models import AccountRecord, EvidenceItem


class MockCRMStore:
    """Read-only mock CRM + evidence repository isolated strictly to synthetic fixtures."""

    def __init__(
        self,
        accounts: dict[str, AccountRecord],
        evidence: dict[str, list[EvidenceItem]],
    ) -> None:
        self._accounts = accounts
        self._evidence = evidence

    @classmethod
    def from_json(cls, path: Path | str) -> MockCRMStore:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        accounts: dict[str, AccountRecord] = {}
        evidence: dict[str, list[EvidenceItem]] = {}
        for entry in raw.get("accounts", []):
            ev_raw = entry.get("evidence", [])
            acct_data = {k: v for k, v in entry.items() if k != "evidence"}
            acct = AccountRecord.model_validate(acct_data)
            accounts[acct.account_id] = acct
            evidence[acct.account_id] = [EvidenceItem.model_validate(e) for e in ev_raw]
        return cls(accounts=accounts, evidence=evidence)

    def list_accounts(self) -> list[AccountRecord]:
        return list(self._accounts.values())

    def get_account(self, account_id: str) -> AccountRecord | None:
        return self._accounts.get(account_id)

    def get_evidence(self, account_id: str) -> list[EvidenceItem]:
        return list(self._evidence.get(account_id, []))
