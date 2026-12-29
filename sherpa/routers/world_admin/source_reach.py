"""参照元フォルダの到達確認。取り込み中の定期取得では、実行中の確認をパスごとに共有し、待ち時間と同時数を抑える。ルートは持たない。
設計: docs/design/operations.md「ログ・点検・解析用ログの回収」
"""
from __future__ import annotations

import stat
import threading
import time
from concurrent.futures import Future
from pathlib import Path

_REACH_WAIT_SEC = 1.0   # 1 回の応答が待つ上限（同時数の空き待ちを含む）
_REACH_LIMIT = 4        # 同時に確認するパスの数。止まった確認は、戻るまで枠を持ち続ける

# 実行中の確認だけを持つ。終わった結果は残さない（次の取得は必ず確かめ直す）。
_reach_running: dict[str, Future[bool]] = {}
_reach_changed = threading.Condition()


def is_directory(root_path: str) -> bool:
    """`root_path` への `stat(follow_symlinks=False)` 1 回で、フォルダに届くかを返す。"""
    try:
        return stat.S_ISDIR(Path(root_path).stat(follow_symlinks=False).st_mode)
    except OSError:
        return False


def is_directory_shared(root_path: str) -> bool:
    """`is_directory` を、同じパスの実行中の確認と共有して返す。`_REACH_WAIT_SEC` 以内に確かめられなければ False。"""
    deadline = time.monotonic() + _REACH_WAIT_SEC
    # ① 実行中の確認に加わる。無ければ空きを待って始める
    with _reach_changed:
        while (found := _reach_running.get(root_path)) is None:
            if len(_reach_running) < _REACH_LIMIT:
                found = Future()
                try:
                    # 止まったマウントで終了を妨げないよう、終了時に join されるプールは使わない
                    threading.Thread(target=_run_reach, args=(root_path, found), name="source-reach", daemon=True).start()
                except RuntimeError:
                    return False
                _reach_running[root_path] = found
                break
            if not _reach_changed.wait(deadline - time.monotonic()):
                return False
    # ② 残り時間だけ結果を待つ
    try:
        return found.result(timeout=max(0.0, deadline - time.monotonic()))
    except TimeoutError:
        return False


def _run_reach(root_path: str, found: Future[bool]) -> None:
    """確認を 1 回行い、共有の表から外してから結果を渡す（終わった結果に後の取得を加わらせない）。"""
    reachable = False
    try:
        reachable = is_directory(root_path)
    finally:
        with _reach_changed:
            del _reach_running[root_path]
            _reach_changed.notify_all()
        found.set_result(reachable)
