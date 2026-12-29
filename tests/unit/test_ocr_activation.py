"""初回の登録後に、見本専用の OCR を通常へ 1 度だけ切り替える。"""
from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest

from sherpa.ingest import ingest_worker as worker
from sherpa.ingest import ocr_activation as activation
from sherpa.ingest import ocr_watchdog

SECRET = "dummy-secret-output"


def _sample(worker_id="sample-1"):
    return {"worker_id": worker_id, "metadata": {"samples_only": True}}


def _manual(worker_id="sample-1"):
    """自動復旧の上限に達し、手動の再起動を待つ見本専用のワーカー。"""
    return {**_sample(worker_id), "available": False, "unavailable_reason": ocr_watchdog.MANUAL_REASON}


def _world(**changes):
    return {"world_id": "demo", "root_path": "/demo/docs", "created_at": "t1", "last_sig": "sig", **changes}


@pytest.fixture
def host(tmp_path, monkeypatch, caplog):
    """DB と置き場だけを差し替える。スクリプトは偽物を実際に起動し、作業フォルダに引数を残す。"""
    env = SimpleNamespace(enabled=True, workers=[_sample()], worlds=[_world()], publication=None, started=[])
    script = tmp_path / "scripts/ocr/ocr-up.sh"
    script.parent.mkdir(parents=True)

    def set_script(tail):
        script.write_text(f'printf "%s\\n" "$*" >> calls\necho {SECRET}\necho {SECRET} >&2\n{tail}\n')

    def calls():
        path = tmp_path / "calls"
        return path.read_text().splitlines() if path.exists() else []

    env.set_script, env.calls, env.root = set_script, calls, tmp_path
    env.should_stop = lambda: False
    env.activate = lambda: activation.activate_registered(
        on_start=env.started.append, should_stop=lambda: env.should_stop())
    set_script("exit 0")
    monkeypatch.setattr(activation, "APP_ROOT", tmp_path)
    monkeypatch.setattr(activation.log_setup, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(activation.ocr_switch, "enabled", lambda: env.enabled)
    monkeypatch.setattr(activation.ocr_jobs, "worker_availability_summary", lambda profile: {"workers": env.workers})
    monkeypatch.setattr(activation.store, "list_worlds_db", lambda: env.worlds)
    monkeypatch.setattr(activation.state, "read", lambda world: env.publication)
    logger = logging.getLogger("sherpa")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, caplog.handler])
    caplog.set_level(logging.INFO, logger="sherpa")
    return env


def test_switches_once_per_sample_worker_and_registration(host, caplog):
    host.activate()
    host.activate()
    assert host.calls() == ["--activate-registered"]
    assert host.started == ["demo"]
    assert "起動を指示しました（稼働は未確認）" in caplog.text
    assert SECRET not in caplog.text

    host.worlds = [_world(created_at="t2")]
    host.activate()
    host.workers = [_sample("sample-2")]
    host.activate()
    assert len(host.calls()) == 3


def test_new_worker_beside_a_tried_one_does_not_retry(host):
    host.activate()
    host.workers = [_sample(), _sample("sample-2")]
    host.activate()
    assert len(host.calls()) == 1


def test_other_ingest_worker_holding_the_lock_prevents_a_second_run(host):
    with (host.root / activation.ATTEMPTS_FILE).open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        host.activate()
        assert host.calls() == []
    host.activate()
    assert len(host.calls()) == 1


@pytest.mark.parametrize("tail, timeout, reason", [("exit 3", 30, "終了コード 3"), ("sleep 30", 0.2, "時間切れ")])
def test_failure_warns_with_manual_step_and_is_not_repeated(host, monkeypatch, caplog, tail, timeout, reason):
    host.set_script(tail)
    monkeypatch.setattr(activation, "TIMEOUT_SEC", timeout)
    host.activate()
    assert reason in caplog.text and "make up" in caplog.text
    assert SECRET not in caplog.text
    host.activate()
    assert host.started == ["demo"]


def test_stop_before_the_script_leaves_the_attempt_for_the_next_start(host):
    host.should_stop = lambda: True
    host.activate()
    assert host.calls() == [] and host.started == []
    assert not (host.root / activation.ATTEMPTS_FILE).exists()
    host.should_stop = lambda: False
    host.activate()
    assert len(host.calls()) == 1


def test_stop_right_before_the_launch_does_not_start_the_script(host, caplog):
    host.should_stop = lambda: bool(host.started)
    host.activate()
    assert host.started == ["demo"] and host.calls() == []
    assert "停止要求" in caplog.text and "make up" in caplog.text


def _wait_until_gone(pid):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.01)
    return False


def test_stop_while_waiting_kills_the_whole_group(host, monkeypatch, caplog):
    host.set_script("sleep 30 &\necho $! > child.tmp\nmv child.tmp child\nwait")
    child = host.root / "child"
    host.should_stop = child.exists
    monkeypatch.setattr(activation, "STOP_CHECK_SEC", 0.02)
    host.activate()
    assert _wait_until_gone(int(child.read_text()))
    assert "停止要求" in caplog.text and "make up" in caplog.text
    assert SECRET not in caplog.text
    host.should_stop = lambda: False
    host.activate()
    assert len(host.calls()) == 1


def test_confirmed_root_hash_is_passed_only_to_the_script(host, monkeypatch):
    monkeypatch.delenv(activation.EXPECTED_ROOT_ENV, raising=False)
    host.worlds = [_world(root_path="/demo/資料 1")]
    host.set_script('printf "%s" "$SHERPA_OCR_EXPECTED_ROOT_SHA256" > root_hash')
    host.activate()
    assert (host.root / "root_hash").read_text() == hashlib.sha256("/demo/資料 1".encode()).hexdigest()
    assert activation.EXPECTED_ROOT_ENV not in os.environ


def test_missing_run_dir_is_created_privately(host, monkeypatch):
    run_dir = host.root / "var/run"
    monkeypatch.setattr(activation.log_setup, "run_dir", lambda: run_dir)
    host.activate()
    host.activate()
    assert len(host.calls()) == 1
    assert run_dir.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("changes", [
    {"enabled": False},
    {"workers": []},
    {"workers": [{"worker_id": "normal", "metadata": {}}]},
    {"workers": [_sample(), {"worker_id": "normal", "metadata": None}]},
    {"workers": [_manual()]},
    {"workers": [_sample(), _manual("sample-2")]},
    {"worlds": []},
    {"worlds": [_world(), _world(world_id="other")]},
    {"worlds": [_world(last_sig=None)]},
    {"worlds": [_world(last_sig="")]},
    {"publication": {"live": {"status": "building", "sig": "sig"}}},
    {"publication": {"live": {"status": "ready", "sig": None}}},
    {"publication": {"live": {"status": "ready"}}},
    {"publication": {"live": None}},
])
def test_not_applicable_never_runs_the_script(host, changes):
    vars(host).update(changes)
    host.activate()
    assert host.calls() == [] and host.started == []
    assert not (host.root / activation.ATTEMPTS_FILE).exists()


def test_ready_publication_with_sig_counts_as_completed(host):
    host.worlds, host.publication = [_world(last_sig=None)], {"live": {"status": "ready", "sig": "sig"}}
    host.activate()
    assert len(host.calls()) == 1


@pytest.fixture
def idle_loop(host, monkeypatch):
    """依頼の無い待機のループを、検索への反映が 1 度呼ばれるまで回す。"""
    from sherpa.ingest import ocr_followup

    host.queued, host.followups, host.states = (0, 0), [], []
    stop = threading.Event()

    def run_pass(**kwargs):
        host.followups.append(len(host.calls()))
        stop.set()
        return 1.0

    monkeypatch.setattr(worker, "_terminate", stop)
    monkeypatch.setattr(worker, "OCR_FOLLOWUP_FIRST_DELAY_SEC", 0.0)
    monkeypatch.setattr(worker.store, "claim_queued_run", lambda *a: None)
    monkeypatch.setattr(worker.store, "count_queued_runs", lambda version: host.queued)
    monkeypatch.setattr(worker.store, "list_claimants_of_extracting_runs", lambda: [])
    monkeypatch.setattr(ocr_followup, "run_pass", run_pass)
    host.beat = SimpleNamespace(set_state=lambda state, **kw: host.states.append((state, kw.get("label"))))
    return host


def test_idle_worker_switches_before_the_followup(idle_loop):
    assert worker._wait_and_process("w", "v", idle_loop.beat) is False
    assert idle_loop.followups == [1]
    assert ("running", "OCR の切り替え") in idle_loop.states


def test_worker_stop_request_reaches_the_switch(idle_loop):
    worker._terminate.set()
    worker._activate_registered_ocr(idle_loop.beat)
    assert idle_loop.calls() == [] and idle_loop.states == []


def test_check_error_is_reported_and_followup_continues(idle_loop, monkeypatch, caplog):
    def broken():
        raise RuntimeError(SECRET)

    monkeypatch.setattr(activation.store, "list_worlds_db", broken)
    worker._wait_and_process("w", "v", idle_loop.beat)
    assert idle_loop.followups == [0]
    assert "RuntimeError" in caplog.text and "make up" in caplog.text and SECRET not in caplog.text


def test_waiting_ingest_comes_first(idle_loop):
    idle_loop.queued = (1, 0)
    worker._ocr_followup_pass("v", idle_loop.beat)
    assert idle_loop.calls() == [] and idle_loop.followups == []
