"""常駐する OCR ワーカーの監視役。生存の記録が長く途絶えた自分のワーカーだけを、回数を限って起動し直す。

設計: docs/design/rag.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from . import ocr_engine, ocr_liveness

_log = logging.getLogger("sherpa")

MANUAL_REASON = "watchdog_manual_restart"
_DB_CALL_SECONDS = 8.0
_INFERENCE_MARGIN_SECONDS = 60.0

_EXITED, _STOPPED, _STALLED = "exited", "stopped", "stalled"


@dataclass(frozen=True)
class Limits:
    """監視の期限（秒）と、監視役が生きている間の復旧回数の上限。"""

    stall: float
    startup: float
    status_interval: float = 15.0
    stop_grace: float = 30.0
    kill_grace: float = 10.0
    db_retry: float = 30.0
    poll: float = 0.5
    max_recoveries: int = 3


def limits_for(args: Any) -> Limits:
    """ワーカーの引数から期限を決める。推論 1 件の上限・lease・記録の間隔・巡回の待ちのどれよりも長くする。"""
    stall = max(300.0, args.inference_timeout_seconds + _INFERENCE_MARGIN_SECONDS,
                2 * args.lease_seconds, 4 * args.heartbeat_seconds) + args.poll_seconds
    return Limits(stall=stall, startup=max(600.0, stall), status_interval=args.heartbeat_seconds)


class BoundedCall:
    """DB への操作を時間を限って行う。前の操作が終わっていなければ重ねずに失敗とする。

    守ること: 失敗が続く間、警告は最初の 1 回だけ出す。
    """

    def __init__(self, seconds: float = _DB_CALL_SECONDS):
        self._seconds = seconds
        self._thread: threading.Thread | None = None
        self._failing = False

    def __call__(self, operation: Callable[[], object]) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return False
        outcome: list[str | None] = []

        def body() -> None:
            try:
                operation()
                outcome.append(None)
            except Exception as exc:
                outcome.append(type(exc).__name__)

        self._thread = threading.Thread(target=body, name="ocr-watchdog-db", daemon=True)
        self._thread.start()
        self._thread.join(self._seconds)
        error = outcome[0] if outcome else "時間切れ"
        if error and not self._failing:
            _log.warning("ocr_watchdog: DB を使えません（%s・使えるようになるまで再試行します）", error)
        self._failing = error is not None
        return not self._failing


def _db_connection():
    """1 回ごとに閉じる監視役の接続。守ること: プールとスキーマの初期化を使わず、接続・実行・無応答を `_DB_CALL_SECONDS` 前後で打ち切る。"""
    from ..store.db import _connect
    return _connect(connect_timeout=3, options="-c statement_timeout=3000",
                    keepalives_idle=2, keepalives_interval=2, keepalives_count=2)


def _probe_heartbeat_table() -> None:
    """生存の記録の表へ書ける状態かを確かめる（行は書かない）。表がまだ無いときは書けるとみなす。"""
    import psycopg

    try:
        with _db_connection() as connection:
            connection.execute("LOCK TABLE ocr_worker_heartbeats IN ROW EXCLUSIVE MODE")
    except psycopg.errors.UndefinedTable:
        pass


def _record_manual_wait(worker_id: str, stopping: bool) -> None:
    """自動の復旧をやめ、手動の再起動を待っていることを生存の記録に残す。"""
    from psycopg.types.json import Json

    metadata = {"samples_only": True} if os.environ.get("SHERPA_OCR_SAMPLES_ONLY") == "1" else {}
    with _db_connection() as connection:
        connection.execute(
            "INSERT INTO ocr_worker_heartbeats (worker_id, engine_profile_hash, available, unavailable_reason, "
            "model_hashes_valid, status, metadata) VALUES (%s,%s,false,%s,false,%s,%s) "
            "ON CONFLICT (worker_id) DO UPDATE SET engine_profile_hash=EXCLUDED.engine_profile_hash, "
            "available=EXCLUDED.available, unavailable_reason=EXCLUDED.unavailable_reason, "
            "model_hashes_valid=EXCLUDED.model_hashes_valid, status=EXCLUDED.status, metadata=EXCLUDED.metadata, "
            "last_seen_at=now()",
            (worker_id.strip(), ocr_engine.profile_hash(), MANUAL_REASON, "stopping" if stopping else "unavailable",
             Json(metadata)),
        )


def _signal_group(pgid: int, signum: int) -> bool:
    """プロセスグループへ合図を送る。グループが残っていれば True。"""
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Watchdog:
    """ワーカーを専用のプロセスグループで動かし、終わり・停止要求・途絶を見分ける。

    守ること: 前のワーカーのグループが消えたと確かめるまで、次のワーカーを起動しない。
    """

    def __init__(self, command: list[str], limits: Limits, *, db_ready: Callable[[], bool],
                 record_manual: Callable[[bool], object]):
        self._command = command
        self._limits = limits
        self._db_ready = db_ready
        self._record_manual = record_manual
        self._stopping = False

    def _request_stop(self, _signum: int, _frame: Any) -> None:
        self._stopping = True

    def run(self) -> int:
        """ワーカーが自分で終わるか停止を求められるまで監視し、終了コードを返す。"""
        previous = {signum: signal.signal(signum, self._request_stop) for signum in (signal.SIGTERM, signal.SIGINT)}
        try:
            return self._supervise()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def _supervise(self) -> int:
        # ① ワーカーを 1 回動かす ② 停止・復旧前の終了はそのまま返す ③ 上限なら手動待ち ④ DB が戻ってから起動し直す
        recoveries = 0
        while True:
            cause, code, group_gone = self._run_worker()
            if cause == _STOPPED:
                return code
            if not group_gone:
                return self._wait_manual("前のワーカーのプロセスが残っています")
            # 復旧後の異常終了も同じ回数に数える（コンテナの再起動で回数を戻さない）
            if cause == _EXITED and (code == 0 or recoveries == 0):
                return code
            if recoveries >= self._limits.max_recoveries:
                return self._wait_manual(f"自動復旧の上限 {self._limits.max_recoveries} 回に達しました")
            while not self._stopping and not self._db_ready():
                self._pause(self._limits.db_retry)
            if self._stopping:
                return 0
            recoveries += 1
            _log.warning("ocr_watchdog: OCR ワーカーを起動し直します（%s・%d/%d 回目）",
                         "生存の記録の途絶" if cause == _STALLED else f"終了コード {code}",
                         recoveries, self._limits.max_recoveries)

    def _run_worker(self) -> tuple[str, int, bool]:
        """ワーカーを 1 回動かし、終わり方・終了コード・グループが消えたかを返す。"""
        read_fd, write_fd = os.pipe()
        try:
            try:
                worker = subprocess.Popen(
                    self._command, env={**os.environ, ocr_liveness.BEAT_FD_ENV: str(write_fd)},
                    pass_fds=(write_fd,), start_new_session=True,
                )
            finally:
                os.close(write_fd)
            try:
                cause = self._watch(worker, read_fd)
            finally:
                group_gone = self._end_group(worker)
        finally:
            os.close(read_fd)
        code = worker.returncode if worker.returncode is not None else -signal.SIGKILL
        return cause, code if code >= 0 else 128 - code, group_gone

    def _watch(self, worker: subprocess.Popen, read_fd: int) -> str:
        """通知が届くたびに期限を延ばす。DB へ書けない間は途絶と数えず、書けるようになってから期限を測り直す。"""
        limits = self._limits
        deadline = time.monotonic() + limits.startup
        db_down = False
        while True:
            if self._stopping:
                self._stop_worker(worker)
                return _STOPPED
            if worker.poll() is not None:
                return _EXITED
            if self._received(read_fd, limits.poll):
                deadline, db_down = time.monotonic() + limits.stall, False
                continue
            if time.monotonic() < deadline:
                continue
            if not self._db_ready():
                if not db_down:
                    _log.warning("ocr_watchdog: DB へ生存を記録できないため、復旧せずに待ちます")
                deadline, db_down = time.monotonic() + limits.db_retry, True
            elif db_down:
                deadline, db_down = time.monotonic() + limits.stall, False
            elif self._received(read_fd, 0):
                deadline = time.monotonic() + limits.stall
            elif not self._stopping:
                return _STALLED

    @staticmethod
    def _received(read_fd: int, timeout: float) -> bool:
        """`timeout` 秒まで通知を待つ。閉じたパイプでは空回りしないよう待ってから False を返す。"""
        if not select.select([read_fd], [], [], timeout)[0]:
            return False
        if os.read(read_fd, 65536):
            return True
        time.sleep(timeout)
        return False

    def _stop_worker(self, worker: subprocess.Popen) -> None:
        """停止要求をワーカー本体へ渡し、通常の後始末を待つ。"""
        worker.send_signal(signal.SIGTERM)
        try:
            worker.wait(self._limits.stop_grace)
        except subprocess.TimeoutExpired:
            _log.warning("ocr_watchdog: OCR ワーカーが停止要求に応じないため強制終了します")

    def _end_group(self, worker: subprocess.Popen) -> bool:
        """ワーカーと子孫を終わらせる。全部消えたと確かめられたら True。"""
        if worker.poll() is None and _signal_group(worker.pid, signal.SIGTERM):
            try:
                worker.wait(self._limits.kill_grace)
            except subprocess.TimeoutExpired:
                pass
        deadline = time.monotonic() + self._limits.kill_grace
        while _signal_group(worker.pid, signal.SIGKILL):
            if worker.poll() is not None:
                # 監視役が PID 1 のときに引き取った子孫を回収する
                try:
                    os.waitpid(-worker.pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def _pause(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self._stopping and (left := deadline - time.monotonic()) > 0:
            time.sleep(min(self._limits.poll, left))

    def _wait_manual(self, reason: str) -> int:
        """ワーカーを起動せず、停止を求められるまで手動の再起動を待つ。終了しないのでコンテナの自動再起動も起きない。"""
        _log.error("ocr_watchdog: %s。自動復旧を止めました。OCR ワーカーを手動で再起動してください", reason)
        while not self._stopping:
            self._record_manual(False)
            self._pause(self._limits.status_interval)
        self._record_manual(True)
        return 0


def run(worker_main: Callable[[], int], parse_args: Callable[[list[str] | None], Any]) -> int:
    """`python -m sherpa.ingest.ocr_worker` の入口。常駐なら監視役になり、`--once` と監視下の起動は本体を直接動かす。"""
    if ocr_liveness.BEAT_FD_ENV in os.environ:
        ocr_liveness.attach()
        return worker_main()
    args = parse_args(None)
    if args.once:
        return worker_main()
    # 起動し直しても同じワーカーの行を更新するよう、worker_id を固定して渡す
    command = [sys.executable, "-m", "sherpa.ingest.ocr_worker", *sys.argv[1:], f"--worker-id={args.worker_id}"]
    probe, record = BoundedCall(), BoundedCall()
    return Watchdog(
        command, limits_for(args), db_ready=lambda: probe(_probe_heartbeat_table),
        record_manual=lambda stopping: record(lambda: _record_manual_wait(args.worker_id, stopping)),
    ).run()
