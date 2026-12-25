"""Report structure shared by preflight and live diagnostics."""

from __future__ import annotations

from typing import TypedDict


class Check(TypedDict):
    status: str
    message: str
    details: dict[str, object]


class Report(TypedDict):
    status: str
    checks: dict[str, Check]


def check(status: str, message: str, **details: object) -> Check:
    return {"status": status, "message": message, "details": details}


def report(checks: dict[str, Check], success: str) -> Report:
    statuses = {item["status"] for item in checks.values()}
    overall = "fail" if "fail" in statuses else "warn" if "warn" in statuses else success
    return {"status": overall, "checks": checks}
