"""OCR ワーカーの監視役: 途絶の見分け・復旧の回数・子孫の後始末（ワーカーは合成の小さなプロセス）。"""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from sherpa import ocr_diagnostics, ops_resources
from sherpa.ingest import ocr_engine, ocr_liveness, ocr_memgate, ocr_watchdog, ocr_worker

# 起動ごとに starts へ 1 行足し、何回目の起動か（n）で振る舞いを変える
_PRELUDE = """
import os, signal, subprocess, sys, time
folder = sys.argv[1]
fd = int(os.environ["SHERPA_OCR_WATCHDOG_FD"])
def beat():
    os.write(fd, b".")
with open(folder + "/starts", "a") as f:
    f.write(str(os.getpid()) + "\\n")
n = len(open(folder + "/starts").readlines())
"""


def _limits(**changes) -> ocr_watchdog.Limits:
    values = {"stall": 0.3, "startup": 10.0, "status_interval": 0.02, "stop_grace": 5.0, "kill_grace": 5.0,
              "db_retry": 0.02, "poll": 0.02, "max_recoveries": 2, **changes}
    return ocr_watchdog.Limits(**values)


def _run(tmp_path: Path, body: str, *, db_ready=lambda: True, **changes):
    """監視役を動かし、終了コード・起動した pid・手動待ちの記録を返す。手動待ちに入ったら停止を要求する。"""
    manual: list[bool] = []

    def record(stopping: bool) -> None:
        manual.append(stopping)
        if not stopping:
            os.kill(os.getpid(), signal.SIGTERM)

    command = [sys.executable, "-I", "-S", "-c", _PRELUDE + body, str(tmp_path)]
    code = ocr_watchdog.Watchdog(command, _limits(**changes), db_ready=db_ready, record_manual=record).run()
    pids = [int(line) for line in (tmp_path / "starts").read_text().splitlines()]
    return code, pids, manual


def _assert_gone(pid: int) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    pytest.fail("プロセスが残っている")


def test_worker_that_keeps_recording_is_left_alone_past_the_deadline(tmp_path):
    code, pids, manual = _run(tmp_path, "for _ in range(12):\n    beat(); time.sleep(0.05)\n")
    assert (code, len(pids), manual) == (0, 1, [])


@pytest.mark.slow
def test_hung_worker_and_its_child_are_ended_before_one_restart(tmp_path):
    body = """
if n == 1:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-I", "-S", "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE)
    child.stdout.readline()
    open(folder + "/child", "w").write(str(child.pid))
    beat()
    time.sleep(60)
for name in (open(folder + "/child").read(), open(folder + "/starts").readline()):
    try:
        os.kill(int(name), 0)
    except ProcessLookupError:
        continue
    sys.exit(9)
beat()
"""
    code, pids, manual = _run(tmp_path, body, kill_grace=1.0)
    assert (code, len(pids), manual) == (0, 2, [])
    _assert_gone(int((tmp_path / "child").read_text()))


def test_worker_that_never_records_is_restarted_only_up_to_the_limit(tmp_path):
    code, pids, manual = _run(tmp_path, "time.sleep(60)\n", startup=0.3, max_recoveries=1)
    assert code == 0
    assert len(pids) == 2  # 最初の起動 + 復旧 1 回
    assert manual == [False, True]  # 手動待ちを記録し、停止要求で終わる
    for pid in pids:
        _assert_gone(pid)


def test_crash_after_a_recovery_uses_the_same_limit(tmp_path):
    code, pids, manual = _run(tmp_path, "if n == 1:\n    time.sleep(60)\nsys.exit(1)\n", startup=0.3)
    assert (code, len(pids), manual) == (0, 3, [False, True])


def test_exit_code_before_any_recovery_is_passed_through(tmp_path):
    code, pids, manual = _run(tmp_path, "sys.exit(2)\n")
    assert (code, len(pids), manual) == (2, 1, [])


def test_db_outage_does_not_restart_and_does_not_use_up_recoveries(tmp_path):
    probes: list[int] = []
    body = "beat()\nwhile not os.path.exists(folder + '/up'):\n    time.sleep(0.01)\nbeat()\n"

    def db_ready() -> bool:
        probes.append(1)
        if len(probes) == 5:
            (tmp_path / "up").touch()
        return False

    code, pids, manual = _run(tmp_path, body, db_ready=db_ready, stall=0.1)
    assert (code, len(pids), manual) == (0, 1, [])
    assert len(probes) >= 5


def test_worker_still_hung_after_the_db_returns_gets_a_fresh_deadline_then_restarts(tmp_path):
    seen: list[float] = []

    def db_ready() -> bool:
        seen.append(time.monotonic())
        return len(seen) > 2

    code, pids, manual = _run(tmp_path, "beat()\nif n == 1:\n    time.sleep(60)\n", db_ready=db_ready, stall=0.2)
    assert (code, len(pids), manual) == (0, 2, [])
    assert seen[3] - seen[2] >= 0.2  # DB が戻った確認の後、期限を測り直してから途絶と決める


def test_stop_request_lets_the_worker_finish_and_never_restarts(tmp_path):
    body = """
def stop(*_):
    time.sleep(0.2)
    open(folder + "/cleaned", "w").close()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
beat()
open(folder + "/ready", "w").close()
time.sleep(60)
"""

    def request_stop() -> None:
        while not (tmp_path / "ready").exists():
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    requester = threading.Thread(target=request_stop, daemon=True)
    requester.start()
    code, pids, manual = _run(tmp_path, body, stall=5.0)
    requester.join(1)
    assert (code, len(pids), manual) == (0, 1, [])
    assert (tmp_path / "cleaned").exists()  # 途絶の期限ではなくワーカー自身の後始末で終わる
    assert signal.getsignal(signal.SIGTERM) == before


def test_remaining_processes_block_the_next_start(tmp_path, monkeypatch):
    real = ocr_watchdog.Watchdog._end_group
    monkeypatch.setattr(ocr_watchdog.Watchdog, "_end_group", lambda self, worker: real(self, worker) and False)
    code, pids, manual = _run(tmp_path, "time.sleep(60)\n", startup=0.3)
    assert (code, len(pids), manual) == (0, 1, [False, True])


@pytest.fixture
def beat_pipe(monkeypatch):
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    monkeypatch.setenv(ocr_liveness.BEAT_FD_ENV, str(write_fd))
    monkeypatch.setattr(ocr_liveness, "_beat_fd", None)
    ocr_liveness.attach()
    ends = {"read": read_fd, "write": write_fd}
    yield ends
    for fd in ends.values():
        try:
            os.close(fd)
        except OSError:
            pass


def test_beat_is_sent_only_after_the_db_write_succeeds(beat_pipe, monkeypatch):
    availability = ocr_engine.OCRAvailability(True, None, True, "", None, None, None, None, {}, ocr_engine.profile_hash())
    outcomes = iter([RuntimeError("db down"), {}])

    def record(*_args, **_kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ocr_worker.ocr_jobs, "record_worker_heartbeat", record)
    heartbeat = ocr_worker._heartbeat_recorder("w-1", availability, ocr_memgate.IdleUnload(0),
                                               ocr_memgate.MemGate(min_free_mb=0), 15.0)
    with pytest.raises(RuntimeError):
        heartbeat("idle")
    with pytest.raises(BlockingIOError):
        os.read(beat_pipe["read"], 10)
    heartbeat("idle")
    assert os.read(beat_pipe["read"], 10) == b"."
    assert ocr_liveness.BEAT_FD_ENV not in os.environ and not os.get_inheritable(beat_pipe["write"])


def test_worker_asks_itself_to_stop_when_the_watchdog_is_gone(beat_pipe, monkeypatch):
    sent = []
    monkeypatch.setattr(ocr_liveness.os, "kill", lambda pid, signum: sent.append((pid, signum)))
    os.close(beat_pipe["read"])
    ocr_liveness.report_beat()
    ocr_liveness.report_beat()
    assert sent == [(os.getpid(), signal.SIGTERM)]


def test_paced_records_once_per_interval():
    now, beats = [0.0], []
    pulse = ocr_liveness.paced(beats.append, 15.0, clock=lambda: now[0])
    for now[0] in (1.0, 14.9, 15.0, 16.0, 29.9, 30.0):
        pulse()
    assert beats == ["idle", "idle"]


@pytest.mark.parametrize(("argv", "stall", "startup"), [
    ([], 662.0, 662.0),
    (["--inference-timeout-seconds", "30"], 302.0, 600.0),
    (["--lease-seconds", "1000", "--heartbeat-seconds", "15"], 2002.0, 2002.0),
    (["--lease-seconds", "300", "--heartbeat-seconds", "200", "--poll-seconds", "10"], 810.0, 810.0),
])
def test_deadline_is_longer_than_inference_lease_heartbeat_and_poll(argv, stall, startup):
    limits = ocr_watchdog.limits_for(ocr_worker._parse_worker_args(argv))
    assert (limits.stall, limits.startup) == (stall, startup)


def test_entry_watches_only_the_standing_worker_and_keeps_its_arguments(monkeypatch):
    watched = []

    class FakeWatchdog:
        def __init__(self, command, limits, **_kwargs):
            watched.append(command)

        def run(self):
            return 5

    monkeypatch.delenv(ocr_liveness.BEAT_FD_ENV, raising=False)
    monkeypatch.setattr(ocr_watchdog, "Watchdog", FakeWatchdog)
    monkeypatch.setattr(sys, "argv", ["ocr_worker", "--once"])
    assert ocr_watchdog.run(lambda: 3, ocr_worker._parse_worker_args) == 3 and watched == []

    monkeypatch.setattr(sys, "argv", ["ocr_worker", "--paddle-cache", "/models"])
    assert ocr_watchdog.run(lambda: 3, ocr_worker._parse_worker_args) == 5
    command, = watched
    assert command[1:5] == ["-m", "sherpa.ingest.ocr_worker", "--paddle-cache", "/models"]
    assert ocr_worker._parse_worker_args(command[3:]).worker_id.endswith(f":{os.getpid()}")


def test_stuck_db_call_is_bounded_and_not_stacked():
    release, calls = threading.Event(), []
    bounded = ocr_watchdog.BoundedCall(0.05)

    def stuck() -> None:
        calls.append(1)
        release.wait(5)

    try:
        assert bounded(stuck) is False
        assert bounded(stuck) is False
        assert calls == [1]
    finally:
        release.set()
    bounded._thread.join(1)
    assert bounded(lambda: None) is True


def test_repeated_db_failures_warn_once_per_outage(monkeypatch):
    warnings = []
    monkeypatch.setattr(ocr_watchdog._log, "warning", lambda message, *args: warnings.append(message % args))
    bounded = ocr_watchdog.BoundedCall(5)

    def fail(error):
        raise error

    assert not any(bounded(lambda: fail(error)) for error in (OSError("x"), ValueError("x"), OSError("x")))
    assert len(warnings) == 1 and "OSError" in warnings[0]
    assert bounded(lambda: None) is True
    assert bounded(lambda: fail(OSError("x"))) is False
    assert len(warnings) == 2


_MANUAL_ROW = {"available": False, "model_hashes_valid": False, "status": "unavailable",
               "unavailable_reason": ocr_watchdog.MANUAL_REASON}
_SAMPLE_ROW = {"available": False, "model_hashes_valid": True, "status": "idle", "unavailable_reason": "samples_only"}


@pytest.mark.parametrize(("rows", "count"), [
    ([_MANUAL_ROW], "1 台中 1 台"),
    ([_SAMPLE_ROW, _MANUAL_ROW], "2 台中 1 台"),
    ([_MANUAL_ROW, _SAMPLE_ROW, _MANUAL_ROW], "3 台中 2 台"),
])
def test_resource_view_counts_the_manual_waits(rows, count):
    status, message = ops_resources.ocr_state(
        True, {"available": False, "unavailable_reason": rows[0]["unavailable_reason"], "workers": rows})
    assert status == "ng" and count in message and "手動で再起動" in message and "モデル" not in message


def test_resource_view_shows_a_manual_wait_beside_a_usable_worker():
    usable = {"available": True, "model_hashes_valid": True, "status": "idle", "unavailable_reason": None}
    status, message = ops_resources.ocr_state(True, {"available": True, "workers": [usable, _MANUAL_ROW]})
    assert status == "ok" and "待機中" in message and "手動で再起動" in message


def test_diagnostics_explains_the_manual_wait(monkeypatch):
    row = {"status": "unavailable", "available": False, "model_hashes_valid": False,
           "unavailable_reason": ocr_watchdog.MANUAL_REASON}
    monkeypatch.setattr(ocr_diagnostics.ocr_switch, "enabled", lambda _settings: True)
    monkeypatch.setattr(ocr_diagnostics.ocr_jobs, "worker_availability_summary", lambda *_a, **_kw: {"workers": [row]})
    result = ocr_diagnostics._check("image", {})
    assert result["status"] == "ng" and "手動で再起動" in result["reason"]
