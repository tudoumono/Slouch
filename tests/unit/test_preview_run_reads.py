"""資料の一覧（`build_preview`）が、最新の取り込みの記録を何回・どの列まで読むか（差し替えは DB の読み取りと資料フォルダの場所だけ）。

`extraction_snapshot` は 1 回の要求で 1 度だけ読む。待ちや走査をはさんだ後の確かめ直しと、要求ごとの読み直しは残す。
"""
from __future__ import annotations

import contextlib

import pytest
from fastapi import HTTPException

from sherpa import preview_documents as pd
from sherpa import preview_service as ps
from sherpa import store, worlds
from sherpa.routers.world_admin import base, preview

pytestmark = pytest.mark.unit

_SRC = "gen1/src/PROG1.cbl"


def _blocked(reason):
    return {"flags": [{"doc": _SRC, "reason": reason, "action": "blocked"}]}


class _Db:
    """合成の台帳と取り込みの記録。`snapshots`＝最新の記録の読み取りごとの、`extraction_snapshot` を含めたか。"""

    def __init__(self):
        self.runs = {}
        self.stamp = (2, "t1")
        self.snapshots = []
        self.ledger_reads = 0
        self.snapshot_down = False
        self.during_ledger_read = lambda: None

    def latest(self, world, *, with_snapshot=True, **kw):
        self.snapshots.append(with_snapshot)
        if with_snapshot and self.snapshot_down:
            raise RuntimeError("db down")
        run = self.runs.get(world)
        if run is None:
            return None
        return {k: v for k, v in run.items() if with_snapshot or k != "extraction_snapshot"}

    def ledger(self, world, *, limit):
        self.ledger_reads += 1
        self.during_ledger_read()
        rows = [{"name": "gen1/design/a.md", "doctype": "設計書", "branch": "office", "status": "indexed"},
                {"name": _SRC, "doctype": "COBOL", "branch": "source", "status": "indexed"}]
        return len(rows), rows

    def finish(self, run_id, snapshot=None, *, world="w", status="auto_published"):
        self.runs[world] = {"id": run_id, "status": status, "extraction_snapshot": snapshot or {}}


@pytest.fixture
def db(monkeypatch, tmp_path):
    fake = _Db()
    monkeypatch.setattr(store, "get_latest_run_summary", fake.latest)
    monkeypatch.setattr(store, "ledger_stamp", lambda w: fake.stamp)
    monkeypatch.setattr(store, "count_and_list_documents", fake.ledger)
    monkeypatch.setattr(store, "world_swap_lock_shared", lambda w, **kw: contextlib.nullcontext())
    monkeypatch.setattr(store, "get_latest_published_run_summary", lambda w: None)
    monkeypatch.setattr(store, "get_world_status_row",
                        lambda w, **kw: {"last_sig": "s1", "last_synced_at": "t1", "root_path": None})
    monkeypatch.setattr(worlds, "world_dir", lambda w: tmp_path)
    monkeypatch.setattr(worlds, "world_label", lambda w: w)
    pd._LEDGER_VIEW_CACHE.clear()
    pd._SCAN_CACHE.clear()
    yield fake
    pd._LEDGER_VIEW_CACHE.clear()
    pd._SCAN_CACHE.clear()


def _source_row(out):
    row = next(d for d in out["documents"] if d["name"] == _SRC)
    return row["state"], row["reason"]


def test_snapshot_is_read_once_per_request_and_results_are_the_same(db):
    db.finish(1, _blocked("read_failed"))

    cold = ps.build_preview("w")
    assert db.snapshots == [False, False, True, False]   # 鍵・ロック後の鍵・文書の状態・走査後の確かめ直し

    db.snapshots.clear()
    warm = ps.build_preview("w")
    assert db.snapshots == [True, False]                 # 鍵と文書の状態は同じ記録・走査後の確かめ直し
    assert db.ledger_reads == 1
    assert warm == cold and _source_row(warm) == ("unreadable", "read_failed")


def test_no_run_is_shared_as_no_run_and_not_read_again(db):
    ps.build_preview("w")
    db.snapshots.clear()
    out = ps.build_preview("w")
    assert db.snapshots == [True, False] and _source_row(out) == ("ready", None)


def test_run_is_not_kept_for_the_next_request_or_another_world(db):
    db.finish(1, _blocked("read_failed"))
    db.finish(1, world="other")
    ps.build_preview("w")
    ps.build_preview("other")
    assert _source_row(ps.build_preview("other")) == ("ready", None)

    db.finish(1, _blocked("size_exceeded"))              # id と状態が同じでも、中身は要求ごとに読む
    assert _source_row(ps.build_preview("w")) == ("unreadable", "size_exceeded")

    db.finish(2)
    assert _source_row(ps.build_preview("w")) == ("ready", None)


def test_run_finished_while_reading_the_ledger_is_used_for_the_state(db):
    db.finish(1)
    db.during_ledger_read = lambda: db.finish(2, _blocked("read_failed"))
    assert _source_row(ps.build_preview("w")) == ("unreadable", "read_failed")


def test_key_is_read_again_after_waiting_for_the_lock(db, monkeypatch):
    db.finish(1)
    real = pd._world_lock

    def lock_after_wait(locks, world):
        if locks is pd._LEDGER_VIEW_LOCKS:
            db.finish(2, _blocked("read_failed"))
        return real(locks, world)

    monkeypatch.setattr(pd, "_world_lock", lock_after_wait)
    assert _source_row(ps.build_preview("w")) == ("unreadable", "read_failed")
    assert pd._LEDGER_VIEW_CACHE["w"][0] == (db.stamp, (2, "auto_published"))


def test_view_built_by_another_request_during_the_key_read_still_checks_the_state(db, monkeypatch):
    db.finish(1, _blocked("read_failed"))
    ps.build_preview("w")
    built = pd._LEDGER_VIEW_CACHE.pop("w")

    def stamp_while_another_builds(world):
        pd._LEDGER_VIEW_CACHE["w"] = built
        return db.stamp

    monkeypatch.setattr(store, "ledger_stamp", stamp_while_another_builds)
    db.snapshots.clear()
    assert _source_row(ps.build_preview("w")) == ("unreadable", "read_failed")
    assert db.snapshots == [False, True, False]


def test_ingest_started_during_the_folder_scan_is_noticed(db, monkeypatch):
    db.finish(1)
    ps.build_preview("w")
    pd._SCAN_CACHE.clear()
    real = pd.scan_folders

    def scan_while_ingest_starts(*a):
        db.finish(2, status="queued")
        return real(*a)

    monkeypatch.setattr(pd, "scan_folders", scan_while_ingest_starts)
    assert ps.build_preview("w")["graph_note"] == ps._NOTE_RUNNING


def test_unreadable_run_is_unknown_not_ready_and_recovers(db):
    db.finish(1)
    assert _source_row(ps.build_preview("w")) == ("ready", None)

    db.snapshot_down = True
    out = ps.build_preview("w")
    assert _source_row(out) == ("unknown", None)
    assert out["documents"][0]["state"] == "ready"       # 記録を要しない資料は止めない

    db.snapshot_down = False
    assert _source_row(ps.build_preview("w")) == ("ready", None)


def test_non_admin_is_refused_before_any_read(db, monkeypatch):
    db.finish(1)
    ps.build_preview("w")
    db.snapshots.clear()
    monkeypatch.setattr(base, "_current_user", lambda request: {"uid": "u1", "role": "user"})
    with pytest.raises(HTTPException) as e:
        preview.ingest_preview(None, world="w")
    assert e.value.status_code == 403 and db.snapshots == []
