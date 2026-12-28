"""`store.db.try_world_lock` と、その取得に失敗したときの後始末（unlock しない・必ず close）の配線テスト（DB 不要）。

実際のロックの競合は `tests/integration/test_status_lock_contention.py` で確かめる。
"""
from __future__ import annotations

import pytest

from sherpa.ingest.runs import failed_list
from sherpa.store import db

pytestmark = pytest.mark.unit


class _FakeConn:
    """`got` を `pg_try_advisory_lock` の結果として返す偽接続。`fail_on` を含む SQL は例外にする。"""

    def __init__(self, got=True, fail_on=None):
        self.got, self.fail_on = got, fail_on
        self.closed = False
        self.executed: list = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("db-fault")
        return self

    def fetchone(self):
        return (self.got,)

    def close(self):
        self.closed = True

    def unlocks(self) -> list:
        return [(s, p) for s, p in self.executed if "unlock" in s]


def _patch(monkeypatch, **kw):
    fake = _FakeConn(**kw)
    monkeypatch.setattr(db, "_ensure", lambda: None)
    monkeypatch.setattr(db.psycopg, "connect", lambda dsn, **kwargs: fake)
    return fake


def test_not_acquired_yields_false_without_waiting_or_unlocking(monkeypatch):
    fake = _patch(monkeypatch, got=False)
    with db.try_world_lock("w1") as acquired:
        assert acquired is False
    assert fake.executed == [("SELECT pg_try_advisory_lock(%s)", (db._world_lock_key("w1"),))]
    assert fake.closed is True


def test_acquired_unlocks_the_same_key(monkeypatch):
    fake = _patch(monkeypatch)
    with db.try_world_lock("w1") as acquired:
        assert acquired is True
    assert fake.unlocks() == [("SELECT pg_advisory_unlock(%s)", (db._world_lock_key("w1"),))]
    assert fake.closed is True


def test_unlock_failure_does_not_mask_body_exception(monkeypatch):
    fake = _patch(monkeypatch, fail_on="unlock")
    with pytest.raises(ValueError, match="body-primary"):
        with db.try_world_lock("w1"):
            raise ValueError("body-primary")
    assert fake.closed is True


def test_acquire_failure_propagates_without_unlock_and_closes(monkeypatch):
    fake = _patch(monkeypatch, fail_on="advisory_lock")
    with pytest.raises(RuntimeError, match="db-fault"):
        with db.try_world_lock("w1"):
            pytest.fail("取得に失敗したのに本体へ進んだ")
    assert fake.unlocks() == []
    assert fake.closed is True


@pytest.mark.parametrize("conn_kw, warned", [({"got": False}, 0), ({"fail_on": "try_advisory"}, 1)])
def test_seed_logs_db_fault_but_not_contention(monkeypatch, tmp_path, conn_kw, warned):
    _patch(monkeypatch, **conn_kw)
    logged = []
    monkeypatch.setattr(failed_list.worlds, "derived_dir", lambda w: tmp_path)
    monkeypatch.setattr(failed_list._log, "warning", lambda *a, **kw: logged.append(a))
    monkeypatch.setattr(failed_list, "_seed_failed_docs_locked", lambda w: pytest.fail("ロック無しで補完した"))
    assert failed_list.seed_failed_docs_once("w1") is False
    assert len(logged) == warned
