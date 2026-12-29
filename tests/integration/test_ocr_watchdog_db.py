"""OCR ワーカーの監視役と本物の DB: 生存の記録の更新・手動待ちの記録・書けない間の打ち切り（ワーカーは合成）。"""
from __future__ import annotations

import os
import signal
import sys
import time
import uuid

import pytest

from sherpa import ops_resources, store
from sherpa.ingest import ocr_activation, ocr_engine, ocr_memgate, ocr_watchdog, ocr_worker
from sherpa.store import _db_connections, ocr_jobs
from sherpa.store import db as store_db


@pytest.fixture
def profile(monkeypatch):
    """この試験だけの engine profile。終わりにその行を消す。"""
    try:
        store.init_schema()
    except Exception as exc:
        pytest.skip(f"infra down: {exc}")
    value = "sha256:" + uuid.uuid4().hex * 2
    monkeypatch.setattr(ocr_engine, "profile_hash", lambda *_a: value)
    monkeypatch.setenv("SHERPA_OCR_SAMPLES_ONLY", "1")
    yield value
    with store._connect() as connection:
        connection.execute("DELETE FROM ocr_worker_heartbeats WHERE engine_profile_hash=%s", (value,))


def _heartbeat(worker_id: str, profile: str):
    availability = ocr_engine.OCRAvailability(True, None, True, "", None, None, None, None, {}, profile)
    return ocr_worker._heartbeat_recorder(worker_id, availability, ocr_memgate.IdleUnload(0),
                                          ocr_memgate.MemGate(min_free_mb=0), 15.0)


def _row(worker_id: str) -> dict:
    with store._connect() as connection:
        return connection.execute("SELECT * FROM ocr_worker_heartbeats WHERE worker_id=%s", (worker_id,)).fetchone()


def test_manual_wait_replaces_the_heartbeat_and_a_restarted_worker_clears_it(profile):
    heartbeat = _heartbeat("w-a", profile)
    heartbeat("idle")
    first = _row("w-a")
    heartbeat("processing")
    second = _row("w-a")
    assert second["last_seen_at"] > first["last_seen_at"] and second["status"] == "processing"

    ocr_watchdog._record_manual_wait("w-a", False)
    manual = _row("w-a")
    assert manual["last_seen_at"] > second["last_seen_at"]
    assert (manual["available"], manual["status"], manual["unavailable_reason"], manual["metadata"]) == (
        False, "unavailable", ocr_watchdog.MANUAL_REASON, {"samples_only": True})
    status, message = ops_resources.ocr_state(True, ocr_jobs.worker_availability_summary(profile))
    assert status == "ng" and "1 台中 1 台" in message

    ocr_watchdog._record_manual_wait("w-a", True)
    assert ocr_jobs.worker_availability_summary(profile)["workers"] == []
    heartbeat("idle")
    assert _row("w-a")["available"] and _row("w-a")["unavailable_reason"] is None


def test_activation_waits_until_no_sample_worker_needs_a_manual_restart(profile):
    _heartbeat("w-a", profile)("idle")
    assert ocr_activation._sample_workers() == ["w-a"]
    ocr_watchdog._record_manual_wait("w-b", False)
    assert ocr_activation._sample_workers() == []
    _heartbeat("w-a", profile)("idle")   # 見本専用の行が最新でも、手動待ちの台数を隠さない
    status, message = ops_resources.ocr_state(True, ocr_jobs.worker_availability_summary(profile))
    assert status == "ng" and "2 台中 1 台" in message
    ocr_watchdog._record_manual_wait("w-b", True)
    assert ocr_activation._sample_workers() == ["w-a"]


def test_watchdog_db_calls_use_neither_the_pool_nor_schema_changes(profile, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("監視役が使ってはいけない経路")

    with monkeypatch.context() as patch:
        patch.setattr(_db_connections, "_get_pg_pool", forbidden)
        patch.setattr(store_db, "init_schema", forbidden)
        patch.setattr(store_db, "_inited", False)
        ocr_watchdog._probe_heartbeat_table()
        ocr_watchdog._record_manual_wait("w-a", False)
    assert _row("w-a")["unavailable_reason"] == ocr_watchdog.MANUAL_REASON


@pytest.mark.slow
def test_blocked_table_is_not_ready_and_becomes_ready_again(profile):
    probe = ocr_watchdog.BoundedCall()
    with store._connect() as other:
        other.execute("LOCK TABLE ocr_worker_heartbeats IN ACCESS EXCLUSIVE MODE")
        started = time.monotonic()
        assert probe(ocr_watchdog._probe_heartbeat_table) is False
        assert time.monotonic() - started < ocr_watchdog._DB_CALL_SECONDS
        assert not probe._thread.is_alive()   # サーバー側の期限で終わり、接続が残らない
    assert probe(ocr_watchdog._probe_heartbeat_table) is True


@pytest.mark.slow
def test_hung_worker_reaches_the_limit_and_leaves_the_manual_wait_in_the_db(profile, tmp_path):
    starts = tmp_path / "starts"
    body = "import sys, time\nopen(sys.argv[1], 'a').write('1')\ntime.sleep(60)\n"
    probe, record = ocr_watchdog.BoundedCall(), ocr_watchdog.BoundedCall()
    seen = []

    def record_manual(stopping: bool) -> None:
        assert record(lambda: ocr_watchdog._record_manual_wait("w-a", stopping))
        seen.append((_row("w-a")["status"], ocr_activation._sample_workers()))
        if not stopping:
            os.kill(os.getpid(), signal.SIGTERM)

    limits = ocr_watchdog.Limits(stall=1.0, startup=1.0, status_interval=0.02, stop_grace=5.0, kill_grace=5.0,
                                 db_retry=0.02, poll=0.02, max_recoveries=1)
    code = ocr_watchdog.Watchdog(
        [sys.executable, "-I", "-S", "-c", body, str(starts)], limits,
        db_ready=lambda: probe(ocr_watchdog._probe_heartbeat_table), record_manual=record_manual,
    ).run()
    assert code == 0 and starts.read_text() == "11"   # 最初の起動 + 復旧 1 回
    assert seen == [("unavailable", []), ("stopping", [])]
