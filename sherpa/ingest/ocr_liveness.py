"""OCR ワーカー側の生存の通知（監視役へのパイプ）と、生きているワーカーの読み取り。

設計: docs/design/rag.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import logging
import os
import signal
import time
from typing import Callable

from ..store import ocr_jobs

_log = logging.getLogger("sherpa")

BEAT_FD_ENV = "SHERPA_OCR_WATCHDOG_FD"
_beat_fd: int | None = None


def attach() -> None:
    """監視役から渡されたパイプを受け取る。推論の子プロセスには引き継がない。"""
    global _beat_fd
    fd = int(os.environ.pop(BEAT_FD_ENV))
    os.set_inheritable(fd, False)
    os.set_blocking(fd, False)
    _beat_fd = fd


def report_beat() -> None:
    """生存の記録を DB へ書けたことを監視役へ知らせる。守ること: DB への書き込みが成功した後にだけ呼ぶ。"""
    global _beat_fd
    if _beat_fd is None:
        return
    try:
        os.write(_beat_fd, b".")
    except BlockingIOError:
        pass
    except BrokenPipeError:
        # 監視役がいなくなったワーカーは、通常の停止の手順で終わる
        _beat_fd = None
        os.kill(os.getpid(), signal.SIGTERM)


def paced(heartbeat: Callable[[str], None], interval_seconds: float, *, status: str = "idle",
          clock: Callable[[], float] = time.monotonic) -> Callable[[], None]:
    """長い処理の区切りから何度呼んでも、間隔ごとに 1 回だけ生存を記録する関数を返す。"""
    next_at = clock() + interval_seconds

    def pulse() -> None:
        nonlocal next_at
        if clock() >= next_at:
            heartbeat(status)
            next_at = clock() + interval_seconds
    return pulse


def live_worker_ids(engine_profile_hash: str, within_seconds: float) -> list[str] | None:
    """順位を決める生きているワーカーの一覧。DB を読めないときは None。"""
    try:
        return ocr_jobs.live_worker_ids(engine_profile_hash, within_seconds=within_seconds)
    except Exception:
        _log.warning("ocr_worker: 生きているワーカーを読めないため、前の順位のまま空きを見ます", exc_info=True)
        return None
