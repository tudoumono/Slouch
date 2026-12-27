from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Request

from sherpa import deps, store
from sherpa.ingest import background, resume
from sherpa.publication import state
from sherpa.routers.world_admin import change
from sherpa.store import ingest_queue


def test_interrupted_fill_requires_manual_confirmation(monkeypatch):
    rows = []
    candidates = [
        {"world_id": "a", "op": "refresh", "payload": {"embedding": "fill"}},
        {"world_id": "b", "op": "refresh", "stop_reason": background.LOW_DISK_STOP_REASON},
        {"world_id": "c", "op": "refresh", "payload": {"embedding": "defer"}},
        {"world_id": "d", "op": "refresh", "payload": {}},
    ]
    monkeypatch.setenv("SHERPA_RESUME_INTERRUPTED", "1")
    monkeypatch.setattr(store, "list_worlds_with_interrupted_latest_run", lambda: candidates)
    monkeypatch.setattr(state, "read", lambda wid: None)
    monkeypatch.setattr(store, "session_user", lambda token: {"role": "admin"})
    monkeypatch.setattr(store, "get_world", lambda wid: {"world_id": wid})
    monkeypatch.setattr(ingest_queue, "_ensure", lambda: None)

    def execute(sql, params):
        row = None
        if "pg_try_advisory_xact_lock_shared" in sql:
            row = {"ok": True}
        elif "AS choice" in sql:
            row = {"choice": None}
        elif "COALESCE(op" in sql:
            row = next((r for r in rows if r["version"] in params[1]), None)
        elif "INSERT INTO ingest_runs" in sql:
            row = {"id": len(rows) + 1, "version": params[1], "op": params[4], "payload": params[5].obj,
                   "fingerprint": params[6]}
            rows.append(row)
        else:
            assert "pg_advisory_xact_lock" in sql or "extracting" in sql
        return SimpleNamespace(fetchone=lambda: row, fetchall=list)

    monkeypatch.setattr(ingest_queue, "_connect", lambda: nullcontext(SimpleNamespace(execute=execute)))
    assert resume.resume_interrupted() == ["c", "d"]
    assert [(r["version"], r["payload"]) for r in rows] == [("c", {"embedding": "defer"}), ("d", {})]
    request = Request({"type": "http", "headers": [(b"cookie", (deps._COOKIE + "=sample").encode())]})
    with pytest.raises(HTTPException) as err:
        change.world_refresh("a", request, embedding="fill")
    assert err.value.status_code == 422 and len(rows) == 2
    accepted = change.world_refresh("a", request, embedding="fill", confirm_cost=True)
    assert not accepted["joined"] and rows[-1]["payload"] == {"embedding": "fill"}
    assert change.world_refresh("a", request, embedding="fill", confirm_cost=True)["joined"]
    assert len(rows) == 3
