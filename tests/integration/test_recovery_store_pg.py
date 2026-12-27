"""`sherpa.recovery_store` を実 PG で確かめる。接続先の環境変数が無ければ skip、あるのに繋がらなければ失敗にする。"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest

from sherpa import recovery_store
from sherpa.store import _db_connections

ROOT = Path(__file__).resolve().parents[2]

# 予算を 1 つ使い、使う前の残りを出力する。
SPEND = """
import sys
from sherpa import recovery_store as rs
job = sys.argv[1]
with rs.locked(job):
    left = rs.load(job).get("left", 2)
    if left > 0:
        rs.save(job, {"left": left - 1})
print(left)
"""

CRASH = """
import os, sys
from sherpa import recovery_store as rs
with rs.locked(sys.argv[1]):
    rs.save(sys.argv[1], {"n": 2})
    os._exit(7)
"""

BUMP = """
import sys
from sherpa import recovery_store as rs
job = sys.argv[1]
rs.load(job)
print("ready", flush=True)
sys.stdin.readline()
for _ in range(25):
    with rs.locked(job):
        rs.save(job, {"n": rs.load(job)["n"] + 1})
"""

LOAD = """
import sys
from sherpa import recovery_store as rs
print(rs.load(sys.argv[1]))
"""


@pytest.fixture
def job():
    # 既定の接続先（開発用 DB）へ誤って書き込まないため、明示されたときだけ動かす。
    if not any(os.environ.get(name) for name in ("SHERPA_PG_DSN", "DATABASE_URL", "PGHOST", "PGPORT")):
        pytest.skip("PostgreSQL の接続先が環境変数で指定されていません")
    name = f"test:{uuid.uuid4().hex}"
    assert recovery_store.load(name) == {}
    yield name
    with recovery_store._connect() as conn:
        conn.execute("DELETE FROM recovery_jobs WHERE job LIKE %s", (f"{name}%",))


@pytest.fixture
def short_wait(monkeypatch):
    monkeypatch.setattr(recovery_store, "_LOCK_TIMEOUT_MS", 200)


def _child(code, job, dsn=None):
    return subprocess.Popen(
        [sys.executable, "-c", code, job], cwd=ROOT, text=True,
        env={**os.environ, "SHERPA_PG_DSN": dsn or _db_connections._dsn()},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _run(code, job, dsn=None):
    proc = _child(code, job, dsn)
    try:
        out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    return proc.returncode, out.strip(), err


def _save(job, state):
    with recovery_store.locked(job):
        recovery_store.save(job, state)


def _terminate_held_backend():
    pid = recovery_store._tls.held.conn.info.backend_pid
    with psycopg.connect(_db_connections._dsn(), autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
        deadline = time.monotonic() + 10
        while admin.execute("SELECT 1 FROM pg_stat_activity WHERE pid=%s", (pid,)).fetchone():
            assert time.monotonic() < deadline, "接続が切れない"
            time.sleep(0.05)


def test_state_is_visible_to_others_only_after_commit(job):
    state = {"state": "waiting", "consecutive": 2, "next_at": 1.5, "reason": None}
    with ThreadPoolExecutor(1) as pool, recovery_store.locked(job):
        recovery_store.save(job, state)
        assert recovery_store.load(job) == state
        assert pool.submit(recovery_store.load, job).result(timeout=30) == {}
    assert recovery_store.load(job) == state


def test_budget_survives_across_new_processes(job):
    for expected in ("2", "1", "0", "0"):
        code, out, err = _run(SPEND, job)
        assert (code, out) == (0, expected), err
    assert recovery_store.load(job) == {"left": 0}


def test_exception_rolls_back_and_releases(job):
    _save(job, {"n": 1})
    with pytest.raises(KeyError), recovery_store.locked(job):
        recovery_store.save(job, {"n": 2})
        raise KeyError("x")
    assert recovery_store.load(job) == {"n": 1}
    _save(job, {"n": 3})
    assert recovery_store.load(job) == {"n": 3}


def test_process_crash_rolls_back_and_releases(job):
    _save(job, {"n": 1})
    code, _, err = _run(CRASH, job)
    assert code == 7, err
    with recovery_store.locked(job):
        assert recovery_store.load(job) == {"n": 1}


def test_concurrent_processes_do_not_lose_updates(job):
    children = []

    def kill_all():
        for child in children:
            child.kill()

    watchdog = threading.Timer(120, kill_all)
    watchdog.start()
    try:
        _save(job, {"n": 0})
        children.extend(_child(BUMP, job) for _ in range(4))
        # 起動時間の差で順番に終わってしまわないよう、全員の準備を待ってから同時に競わせる。
        for child in children:
            assert child.stdout.readline().strip() == "ready"
        for child in children:
            child.stdin.write("go\n")
            child.stdin.flush()
        for child in children:
            _, err = child.communicate(timeout=60)
            assert child.returncode == 0, err
    finally:
        watchdog.cancel()
        kill_all()
    assert recovery_store.load(job) == {"n": 100}


def test_different_jobs_do_not_block_each_other(job, short_wait):
    other = f"{job}-other"
    with ThreadPoolExecutor(1) as pool, recovery_store.locked(job):
        pool.submit(_save, other, {"n": 1}).result(timeout=30)
        assert recovery_store.load(other) == {"n": 1}


def test_lock_wait_is_bounded_and_does_not_run_body(job, short_wait):
    entered = threading.Event()

    def contend():
        with recovery_store.locked(job):
            entered.set()

    # 上限が効かず待ち続けても試験が固まらないよう、ロックを先に放してからスレッドの終わりを待つ順にする。
    with ThreadPoolExecutor(1) as pool, recovery_store.locked(job):
        with pytest.raises(psycopg.errors.LockNotAvailable):
            pool.submit(contend).result(timeout=10)
        recovery_store.save(job, {"n": 1})
    assert not entered.is_set()
    assert recovery_store.load(job) == {"n": 1}
    contend()
    assert entered.is_set()


def test_blocked_table_is_an_error_not_unregistered(job, short_wait):
    _save(job, {"n": 1})
    with recovery_store._connect() as blocker:
        # 上限が効かないときは、表のロックを持つ側を切って試験を失敗で終わらせる。
        blocker.execute("SET LOCAL idle_in_transaction_session_timeout = '10s'")
        blocker.execute("LOCK TABLE recovery_jobs IN ACCESS EXCLUSIVE MODE")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            recovery_store.load(job)
        with pytest.raises(psycopg.errors.LockNotAvailable), recovery_store.locked(job):
            recovery_store.load(job)
    assert recovery_store.load(job) == {"n": 1}


def test_swallowed_sql_error_cancels_the_block(job):
    _save(job, {"n": 1})
    with pytest.raises(RuntimeError), recovery_store.locked(job):
        recovery_store.save(job, {"n": 2})
        # JSON としては正しいが jsonb が拒む値で、実際の SQL エラーを起こす。
        with pytest.raises(psycopg.Error):
            recovery_store.save(job, {"n": "\x00"})
    assert recovery_store.load(job) == {"n": 1}


def test_lost_connection_is_not_read_as_unregistered(job):
    _save(job, {"n": 1})
    with pytest.raises(RuntimeError), recovery_store.locked(job):
        _terminate_held_backend()
        with pytest.raises(psycopg.OperationalError):
            recovery_store.load(job)
    assert recovery_store.load(job) == {"n": 1}


def test_lost_connection_at_commit_propagates(job):
    _save(job, {"n": 1})
    with pytest.raises(psycopg.OperationalError), recovery_store.locked(job):
        recovery_store.save(job, {"n": 2})
        _terminate_held_backend()
    assert recovery_store.load(job) == {"n": 1}


def test_unreachable_db_is_an_error_in_new_process(job):
    code, out, err = _run(LOAD, job, dsn="host=127.0.0.1 port=1 dbname=x user=x")
    assert code != 0
    assert out == ""
    assert "OperationalError" in err
