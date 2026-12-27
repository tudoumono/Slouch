"""`sherpa.recovery_store` の単体試験。DB は偽物で、実 PG の排他・DDL の適用は `tests/integration/test_recovery_store_pg.py` で確かめる。"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from sherpa import recovery_store
from sherpa.store import db
from sherpa.store.schema_ingest import INGEST_SCHEMA

JOB = "ingest:12"
OCR_JOB = "ocr:" + "a" * 64


class DbDown(Exception):
    pass


class FakeCursor:
    def __init__(self, row=None):
        self._row = row

    def fetchone(self):
        return self._row


class FakeConn:
    """トランザクションの終わりにまとめて反映し、advisory lock を放す接続。"""

    def __init__(self, database):
        self.db = database
        self.staged = {}
        self.locks = []
        self.aborted = False
        self.bounded = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and not self.aborted:
                if self.db.fail_commit:
                    raise DbDown("commit")
                self.db.rows.update(self.staged)
        finally:
            for lock in self.locks:
                lock.release()
        return False

    def execute(self, sql, args=()):
        self.db.calls.append(sql.split()[0])
        if self.db.fail_on and sql.startswith(self.db.fail_on):
            self.aborted = True
            raise DbDown("execute")
        if sql == f"SET LOCAL lock_timeout = '{recovery_store._LOCK_TIMEOUT_MS}ms'":
            self.bounded = True
            return FakeCursor()
        assert self.bounded, "ロック待ちの上限なしで SQL が流れた"
        if "pg_advisory_xact_lock" in sql:
            lock = self.db.locks.setdefault(args[0], threading.Lock())
            assert lock.acquire(timeout=10)
            self.locks.append(lock)
            return FakeCursor()
        if sql.startswith("SELECT state"):
            raw = self.staged.get(args[0], self.db.rows.get(args[0]))
            return FakeCursor(None if raw is None else {"state": json.loads(raw)})
        assert sql.startswith("INSERT INTO recovery_jobs")
        self.staged[args[0]] = args[1]
        return FakeCursor()


class FakeDb:
    def __init__(self):
        self.rows = {}
        self.locks = {}
        self.calls = []
        self.fail_on = None
        self.fail_commit = False
        self.fail_connect = False

    def connect(self):
        if self.fail_connect:
            raise DbDown("connect")
        return FakeConn(self)


@pytest.fixture
def fake(monkeypatch):
    database = FakeDb()
    monkeypatch.setattr(recovery_store, "_connect", database.connect)
    monkeypatch.setattr(recovery_store, "_ensure", lambda: database.calls.append("ensure"))
    return database


def _in_thread(fn, *args):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(fn, *args).result(timeout=10)


def test_unregistered_job_is_empty(fake):
    assert recovery_store.load(JOB) == {}
    with recovery_store.locked(JOB):
        assert recovery_store.load(JOB) == {}
    assert fake.rows == {}


@pytest.mark.parametrize("job", [JOB, OCR_JOB])
def test_saved_state_is_visible_inside_then_committed(fake, job):
    state = {"state": "waiting", "consecutive": 2, "next_at": 1.5, "reason": None}
    with recovery_store.locked(job):
        recovery_store.save(job, state)
        assert recovery_store.load(job) == state
        assert _in_thread(recovery_store.load, job) == {}
    assert recovery_store.load(job) == state


def test_save_replaces_whole_state(fake):
    with recovery_store.locked(JOB):
        recovery_store.save(JOB, {"a": 1, "b": 2})
    with recovery_store.locked(JOB):
        recovery_store.save(JOB, {"a": 3})
    assert recovery_store.load(JOB) == {"a": 3}


def test_exception_rolls_back_and_releases(fake):
    with recovery_store.locked(JOB):
        recovery_store.save(JOB, {"n": 1})
    with pytest.raises(KeyError), recovery_store.locked(JOB):
        recovery_store.save(JOB, {"n": 2})
        raise KeyError("x")
    with recovery_store.locked(JOB):
        assert recovery_store.load(JOB) == {"n": 1}


def test_schema_is_ensured_before_connecting(fake):
    with recovery_store.locked(JOB):
        pass
    assert fake.calls == ["ensure", "SET", "SELECT"]
    fake.calls.clear()
    recovery_store.load(JOB)
    assert fake.calls == ["ensure", "SET", "SELECT"]


def test_save_requires_lock_on_same_job_and_thread(fake):
    with pytest.raises(RuntimeError):
        recovery_store.save(JOB, {"n": 1})
    with recovery_store.locked(JOB):
        with pytest.raises(RuntimeError):
            recovery_store.save("ingest:13", {"n": 1})
        with pytest.raises(RuntimeError):
            _in_thread(recovery_store.save, JOB, {"n": 1})
    with pytest.raises(RuntimeError):
        recovery_store.save(JOB, {"n": 1})
    assert fake.rows == {}


@pytest.mark.parametrize("inner", [JOB, "ingest:13"])
def test_nested_lock_is_refused(fake, inner):
    with recovery_store.locked(JOB):
        with pytest.raises(RuntimeError), recovery_store.locked(inner):
            pytest.fail("入れ子の本体が動いた")
        recovery_store.save(JOB, {"n": 1})
    assert recovery_store.load(JOB) == {"n": 1}


def test_concurrent_updates_are_not_lost(fake):
    barrier = threading.Barrier(8)

    def bump():
        barrier.wait(timeout=10)
        for _ in range(20):
            with recovery_store.locked(JOB):
                count = recovery_store.load(JOB).get("n", 0)
                recovery_store.save(JOB, {"n": count + 1})

    with ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(bump) for _ in range(8)]:
            future.result(timeout=30)
    assert recovery_store.load(JOB) == {"n": 160}


def test_different_jobs_do_not_block_each_other(fake):
    def other():
        with recovery_store.locked("ingest:13"):
            recovery_store.save("ingest:13", {"n": 1})

    with recovery_store.locked(JOB):
        _in_thread(other)
    assert recovery_store.load("ingest:13") == {"n": 1}


def test_connection_failure_is_not_reported_as_unregistered(fake):
    fake.fail_connect = True
    with pytest.raises(DbDown):
        recovery_store.load(JOB)
    with pytest.raises(DbDown), recovery_store.locked(JOB):
        pytest.fail("ロックなしで本体が動いた")


@pytest.mark.parametrize("fail_on", ["SET LOCAL lock_timeout", "SELECT pg_advisory_xact_lock"])
def test_lock_failure_does_not_run_body(fake, fail_on):
    fake.fail_on = fail_on
    with pytest.raises(DbDown), recovery_store.locked(JOB):
        pytest.fail("ロックなしで本体が動いた")
    fake.fail_on = None
    with recovery_store.locked(JOB):
        recovery_store.save(JOB, {"n": 1})


def test_commit_failure_propagates(fake):
    fake.fail_commit = True
    with pytest.raises(DbDown), recovery_store.locked(JOB):
        recovery_store.save(JOB, {"n": 1})
    assert fake.rows == {}


@pytest.mark.parametrize("fail_on", ["SELECT state", "INSERT"])
def test_swallowed_db_error_still_fails_the_block(fake, fail_on):
    with pytest.raises(RuntimeError), recovery_store.locked(JOB):
        fake.fail_on = fail_on
        with pytest.raises(DbDown):
            recovery_store.load(JOB)
            recovery_store.save(JOB, {"n": 1})
    assert fake.rows == {}


@pytest.mark.parametrize("job", ["", "ingest", "ingest:", "ingest:1\n", "secret text: body", "ocr:" + "a" * 161, None])
def test_invalid_job_is_refused_without_echo(fake, job):
    def enter():
        with recovery_store.locked(job):
            pytest.fail("不正なジョブで本体が動いた")

    for call in (enter, lambda: recovery_store.load(job), lambda: recovery_store.save(job, {"n": 1})):
        with pytest.raises(ValueError) as caught:
            call()
        if job:
            assert job not in str(caught.value)
    assert fake.calls == []


@pytest.mark.parametrize("data", [{}, None, [1], {"n": float("nan")}, {"n": float("inf")}])
def test_invalid_state_is_refused_before_reaching_db(fake, data):
    with recovery_store.locked(JOB), pytest.raises(ValueError):
        recovery_store.save(JOB, data)
    assert "INSERT" not in fake.calls
    assert fake.rows == {}


def test_lock_key_fits_bigint_and_differs_by_job():
    keys = {recovery_store._lock_key(job) for job in (JOB, "ingest:13", OCR_JOB)}
    assert len(keys) == 3
    assert all(-(2 ** 63) <= key < 2 ** 63 for key in keys)


def test_schema_only_adds_one_table_through_existing_init():
    ddl = [stmt for stmt in INGEST_SCHEMA if "recovery_jobs" in stmt]
    assert len(ddl) == 1
    assert ddl[0].startswith("CREATE TABLE IF NOT EXISTS recovery_jobs")
    assert ddl[0] in db._SCHEMA
