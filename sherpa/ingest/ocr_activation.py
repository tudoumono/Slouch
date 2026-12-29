"""初回の登録が終わった後、見本だけを読む OCR ワーカーを、登録した資料フォルダの読み取りへ 1 度だけ切り替える。

設計: docs/design/data.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .. import log_setup, store
from ..publication import state
from ..store import ocr_jobs
from . import ocr_engine, ocr_switch, ocr_watchdog

_log = logging.getLogger("sherpa")

APP_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_SEC = 180.0
STOP_CHECK_SEC = 0.5   # スクリプトの終了を待つあいだに停止要求を確かめる間隔
EXPECTED_ROOT_ENV = "SHERPA_OCR_EXPECTED_ROOT_SHA256"   # 確認後に登録が変わっていないかをスクリプト側で照合する
ATTEMPTS_FILE = "ocr_activation_attempts"   # RUN_DIR の下。ロックと試行の記録を兼ねる


def _sample_workers() -> list[str]:
    """生きている OCR ワーカーが見本専用だけなら、その worker_id。通常のワーカーか、手動の再起動を待つワーカーが居れば空。"""
    rows = ocr_jobs.worker_availability_summary(ocr_engine.profile_hash())["workers"]
    # 守ること: 切り替えは全ワーカーを作り直すため、1 台でも手動待ちなら行わない
    if any(row.get("unavailable_reason") == ocr_watchdog.MANUAL_REASON for row in rows):
        return []
    if not all((row.get("metadata") or {}).get("samples_only") for row in rows):
        return []
    return [str(row["worker_id"]) for row in rows]


def _completed_registration() -> dict | None:
    """登録が 1 件だけで、最初の取り込みが確定していれば、その登録の行。"""
    rows = store.list_worlds_db()
    if len(rows) != 1:
        return None
    row = rows[0]
    publication = state.read(row["world_id"])
    if publication:
        live = publication.get("live") or {}
        done = live.get("status") == "ready" and bool(live.get("sig"))   # 初回の取り込み前でも ready になりうる
    else:
        done = bool(row["last_sig"])   # 取り込みの途中・失敗では空
    return row if done else None


def _attempt_key(worker_id: str, row: dict) -> str:
    pair = [worker_id, row["world_id"], row["root_path"], str(row["created_at"])]
    return hashlib.sha256(json.dumps(pair).encode("utf-8")).hexdigest()


@contextmanager
def _claim(keys: set[str]) -> Iterator[bool]:
    """未試行なら、実行の前に試行を記録して True。ほかのワーカーが実行中・試行済みなら False。"""
    path = Path(log_setup.run_dir()) / ATTEMPTS_FILE
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+", encoding="ascii") as record:
        try:
            fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        record.seek(0)
        if keys & set(record.read().split()):
            yield False
            return
        record.write("".join(f"{key}\n" for key in sorted(keys)))
        record.flush()
        os.fsync(record.fileno())
        yield True


def _run_script(root_path: str, should_stop: Callable[[], bool]) -> str | None:
    """切り替えのスクリプトを実行し、失敗・中断なら理由を返す。出力は秘密を含みうるため捨てる。"""
    if should_stop():
        return "停止要求"
    env = {**os.environ, EXPECTED_ROOT_ENV: hashlib.sha256(os.fsencode(root_path)).hexdigest()}
    try:
        process = subprocess.Popen(
            ["bash", str(APP_ROOT / "scripts/ocr/ocr-up.sh"), "--activate-registered"], cwd=APP_ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        return type(e).__name__
    deadline = time.monotonic() + TIMEOUT_SEC
    while True:
        try:
            code = process.wait(timeout=min(STOP_CHECK_SEC, max(0.0, deadline - time.monotonic())))
            return f"終了コード {code}" if code else None
        except subprocess.TimeoutExpired:
            stopping = should_stop()
            if not stopping and time.monotonic() < deadline:
                continue
        os.killpg(process.pid, signal.SIGKILL)   # スクリプトが起動した docker も止める
        process.wait()
        return "停止要求" if stopping else "時間切れ"


def activate_registered(on_start: Callable[[str], None], should_stop: Callable[[], bool]) -> None:
    """条件がそろったときだけ切り替える。見本ワーカーと登録の組ごとに、失敗・中断も含めて 1 度だけ試す。"""
    if not ocr_switch.enabled():
        return
    workers = _sample_workers()
    if not workers:
        return
    row = _completed_registration()
    if row is None or should_stop():   # 停止中は試行を記録せず、次の起動に任せる
        return
    with _claim({_attempt_key(worker_id, row) for worker_id in workers}) as claimed:
        if not claimed:
            return
        on_start(row["world_id"])
        reason = _run_script(row["root_path"], should_stop)
    if reason:
        _log.warning("OCR を登録した資料フォルダの読み取りへ切り替えられませんでした（%s・自動では繰り返しません）。"
                     "アプリのフォルダで make up を実行してください", reason)
    else:
        _log.info("登録した資料フォルダを読み取る OCR の起動を指示しました（稼働は未確認）")
