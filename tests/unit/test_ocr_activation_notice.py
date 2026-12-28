"""OCR が見本専用のときの案内と、3 か所の表示への反映。"""
from __future__ import annotations

import psycopg
import pytest

from sherpa import ocr_activation_notice as notice
from sherpa import ops_resources, required_tools
from sherpa.ingest import ocr_engine
from sherpa.ingest.derived import ocr_routes
from sherpa.routers.world_admin import ingest_runs
from sherpa.store import ocr_jobs

SAMPLES_ONLY = {"available": False, "unavailable_reason": "samples_only", "workers": [{}]}
DONE = {"world_id": "demo-a", "last_sig": "sig-a"}
STARTED = {"world_id": "demo-b", "last_sig": ""}
NEVER = {"world_id": "demo-c", "last_sig": None}
ALL_NOTICES = [notice.NOT_REGISTERED, notice.INGESTING, notice.NOT_SWITCHED, notice.UNKNOWN]


@pytest.mark.parametrize(("rows", "expected"), [
    ([], notice.NOT_REGISTERED),
    ([NEVER], notice.INGESTING),
    ([STARTED], notice.INGESTING),
    ([DONE], notice.NOT_SWITCHED),
    ([STARTED, DONE], notice.NOT_SWITCHED),
])
def test_registration_selects_notice(monkeypatch, rows, expected):
    monkeypatch.setattr(notice, "list_worlds_db", lambda **_: rows)
    assert notice.samples_only_notice() == expected


def test_registry_read_is_bounded(monkeypatch):
    calls = []
    monkeypatch.setattr(notice, "list_worlds_db", lambda **kwargs: calls.append(kwargs) or [])
    notice.samples_only_notice()
    assert len(calls) == 1
    assert calls[0]["connect_timeout"] > 0 and calls[0]["statement_timeout_ms"] > 0


@pytest.mark.parametrize("error", [psycopg.OperationalError("x"), psycopg.errors.UndefinedTable("x"), TimeoutError("x")])
def test_registry_failure_is_unknown(monkeypatch, error):
    def fail(**_):
        raise error

    monkeypatch.setattr(notice, "list_worlds_db", fail)
    assert notice.samples_only_notice() == notice.UNKNOWN


def test_only_unswitched_notice_asks_for_command():
    assert [n for n in ALL_NOTICES if "make up" in n.message] == [notice.NOT_SWITCHED]
    for automatic in (notice.NOT_REGISTERED, notice.INGESTING):
        assert "OCR が有効な場合は" in automatic.message
        assert "成功後に自動で切り替わります" in automatic.message
    assert "取り込み済み" in notice.NOT_SWITCHED.message
    assert "自動で切り替わります" not in notice.NOT_SWITCHED.message
    assert "確認できませんでした" in notice.UNKNOWN.message
    assert "自動で切り替わります" not in notice.UNKNOWN.message
    assert [n for n in ALL_NOTICES if n.status == "ok"] == [notice.NOT_REGISTERED]


@pytest.mark.parametrize("current", ALL_NOTICES)
def test_ops_state_uses_notice(monkeypatch, current):
    monkeypatch.setattr(notice, "samples_only_notice", lambda: current)
    assert ops_resources.ocr_state(True, SAMPLES_ONLY) == (current.status, current.message)


@pytest.mark.parametrize(("current", "installed", "unknown"), [
    (notice.NOT_REGISTERED, True, False),
    (notice.INGESTING, False, True),
    (notice.NOT_SWITCHED, False, False),
    (notice.UNKNOWN, False, True),
])
def test_required_tools_uses_notice(monkeypatch, current, installed, unknown):
    monkeypatch.setattr(ocr_engine, "profile_hash", lambda: "a" * 64)
    monkeypatch.setattr(ocr_jobs, "worker_availability_summary", lambda *_a, **_k: SAMPLES_ONLY)
    monkeypatch.setattr(notice, "samples_only_notice", lambda: current)
    row = required_tools._ocr_worker()
    assert (row["installed"], row.get("unknown", False), row["detail"]) == (installed, unknown, current.message)


def _workers_status(monkeypatch, summary):
    monkeypatch.setattr(ingest_runs.base, "_current_user", lambda _request: {})
    monkeypatch.setattr(ingest_runs.base, "_require_admin", lambda _user: None)
    monkeypatch.setattr(ingest_runs.worker_status, "snapshot", lambda: {"message": None})
    monkeypatch.setattr(ocr_routes, "ocr_enabled", lambda: True)
    monkeypatch.setattr(ocr_engine, "profile_hash", lambda: "a" * 64)
    monkeypatch.setattr(ocr_jobs, "worker_availability_summary", lambda *_a, **_k: summary)
    return ingest_runs.ingest_workers_status(None)


@pytest.mark.parametrize("current", ALL_NOTICES)
def test_ingest_screen_uses_notice(monkeypatch, current):
    monkeypatch.setattr(notice, "samples_only_notice", lambda: current)
    assert _workers_status(monkeypatch, SAMPLES_ONLY)["ocr_message"] == f"OCR: {current.message}"


@pytest.mark.parametrize("summary", [
    {"available": True, "unavailable_reason": None, "workers": []},
    {"available": False, "unavailable_reason": "worker_not_seen", "workers": []},
    {"available": False, "unavailable_reason": "schema_not_ready", "workers": []},
])
def test_other_states_do_not_read_registry(monkeypatch, summary):
    calls = []
    monkeypatch.setattr(notice, "samples_only_notice", lambda: calls.append(1) or notice.UNKNOWN)
    ops_resources.ocr_state(True, summary)
    _workers_status(monkeypatch, summary)
    required_tools._ocr_worker()
    assert calls == []
