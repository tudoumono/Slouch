"""状況画面の読み出しと取り込みの排他ロックの競合を、実 PostgreSQL の別接続で確かめる（要 Postgres）。

取り込み中は進捗だけを返して初回の補完を行わず、待機中に競合したら次回に譲り、解放後に一度だけ補完する。
`try_world_lock` が取得できなかったロックを unlock しない（サーバーの WARNING が出ない）ことも同時に見る。
"""
from __future__ import annotations

import threading
import uuid

import psycopg
import pytest

from sherpa import store
from sherpa.ingest.runs import failed_list
from sherpa.routers.world_admin import run_summary
from sherpa.store import db
from sherpa.store.replace_rows import RUN_NS

_DOC = "synthetic/a.pdf"


@pytest.fixture
def wid(monkeypatch, tmp_path):
    try:
        store.init_schema()
    except Exception as e:
        pytest.skip(f"DB down: {e}")
    world = "statuslock_" + uuid.uuid4().hex[:8]
    monkeypatch.setattr(failed_list.worlds, "derived_dir", lambda w: tmp_path / w)
    monkeypatch.setattr(failed_list, "_failed_docs_from_derived", lambda w: {_DOC: "source_parse_failed"})
    (tmp_path / world).mkdir()
    yield world
    store.clear_failed_docs(world)
    with store._connect() as c:
        c.execute("DELETE FROM ingest_runs WHERE version=%s", (world,))


@pytest.fixture
def lock_conns(wid, monkeypatch):
    """試験のスレッドが開いた専用接続と、そこへ届いたサーバーの WARNING を集める（索引作成の背景スレッドは除く）。"""
    opened, warnings = [], []
    real_connect, me = psycopg.connect, threading.get_ident()

    def on_notice(diag):
        if diag.severity_nonlocalized == "WARNING":
            warnings.append(diag.message_primary)

    def connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        if threading.get_ident() == me:
            conn.add_notice_handler(on_notice)
            opened.append(conn)
        return conn

    monkeypatch.setattr(db.psycopg, "connect", connect)
    return opened, warnings


def _seeded(world) -> bool:
    return (failed_list.worlds.derived_dir(world) / failed_list._FAILED_DOCS_SEEDED_MARKER).exists()


def _assert_clean(lock_conns):
    opened, warnings = lock_conns
    assert warnings == []
    assert opened and all(conn.closed for conn in opened)


def test_running_ingest_returns_progress_without_seeding(wid, lock_conns):
    run_id = store.start_ingest_run(wid, progress={"stage": "office_md", "done": 1, "total": 9})["id"]
    with psycopg.connect(store._dsn(), autocommit=True) as owner:
        owner.execute("SELECT pg_advisory_lock(%s, %s)", (RUN_NS, run_id))   # 動いている回の印（無いと中断として閉じられる）
        with store.world_lock(wid):
            for done in (3, 4):
                store.update_ingest_run_progress(run_id, {"stage": "office_md", "done": done, "total": 9})
                state = run_summary._run_state(wid)
                assert state["last_run_status"] == "extracting"
                assert state["running_progress"]["done"] == done
        run_summary._run_state(wid)   # world_lock が空いていても、実行中の回があれば補完しない
        assert not _seeded(wid)
        assert store.list_failed_docs(wid) == []
        store.finish_ingest_run(run_id, status="failed")
        assert run_summary._run_state(wid)["failed_files"]["total"] == 1
    assert _seeded(wid)
    _assert_clean(lock_conns)


def test_queued_run_does_not_seed(wid):
    store.add_ingest_run(wid, status="queued")
    assert run_summary._run_state(wid)["last_run_status"] == "queued"
    assert not _seeded(wid)


def test_idle_contention_yields_then_seeds_once_after_release(wid, lock_conns, monkeypatch):
    store.add_ingest_run(wid, status="auto_published")
    with store.world_lock(wid):
        state = run_summary._run_state(wid)
        assert state["last_run_status"] == "auto_published"
        assert state["failed_files"] is None
        assert failed_list.seed_failed_docs_once(wid) is False
        assert not _seeded(wid)

    failed = run_summary._run_state(wid)["failed_files"]
    assert failed["total"] == 1 and failed["items"][0]["doc"] == _DOC
    assert _seeded(wid)

    monkeypatch.setattr(failed_list, "_failed_docs_from_derived", lambda w: pytest.fail("補完が二度走った"))
    assert run_summary._run_state(wid)["failed_files"] == failed
    _assert_clean(lock_conns)


def test_try_world_lock_excludes_and_releases_after_body_error(wid, lock_conns):
    with pytest.raises(ValueError, match="body-primary"):
        with db.try_world_lock(wid) as acquired:
            assert acquired is True
            with db.try_world_lock(wid) as second:
                assert second is False
            raise ValueError("body-primary")
    with db.try_world_lock(wid) as acquired:
        assert acquired is True
    _assert_clean(lock_conns)
