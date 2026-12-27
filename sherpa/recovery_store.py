"""復旧の予算と状態を、ジョブごとの 1 行（`recovery_jobs`）として PostgreSQL に残す。
持つのはジョブの識別文字列と状態の JSON だけ。本文・鍵・URL を状態に入れないのは呼び出し側の責任。
DB の失敗は握らず送出する（予算を読めないまま復旧を続けさせない）。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .store.db import _connect, _ensure

_JOB = re.compile(r"[a-z][a-z0-9_]*:[A-Za-z0-9._:-]{1,160}")

# ロック 1 回あたりの待ちの上限（ジョブの排他と、DDL などが持つ表のロックの両方）。0 は無期限になるため使わない。
_LOCK_TIMEOUT_MS = 10_000


@dataclass
class _Held:
    job: str
    conn: Any
    failed: bool = False


# ContextVar だと文脈の複製で別スレッドへ接続が渡りうるため、スレッドに縛る。
_tls = threading.local()


def _check_job(job: str) -> None:
    # 誤って本文を渡されても漏れないよう、例外に値を載せない。
    if not isinstance(job, str) or _JOB.fullmatch(job) is None:
        raise ValueError("復旧ジョブの識別文字列の形式が正しくありません")


def _lock_key(job: str) -> int:
    return int.from_bytes(hashlib.sha1(f"recovery:{job}".encode()).digest()[:8], "big", signed=True)


def _bound_lock_wait(conn: Any) -> None:
    # プールへ返した接続に設定を残さないよう、トランザクション内に限る。
    conn.execute(f"SET LOCAL lock_timeout = '{_LOCK_TIMEOUT_MS}ms'")


def _held(job: str) -> _Held | None:
    held = getattr(_tls, "held", None)
    return held if held is not None and held.job == job else None


def _execute(held: _Held, sql: str, args: tuple):
    try:
        return held.conn.execute(sql, args)
    except BaseException:
        held.failed = True
        raise


@contextlib.contextmanager
def locked(job: str) -> Iterator[None]:
    """`job` をスレッド・プロセスをまたいで排他する。正常終了でコミット、例外でロールバックし、どちらもロックを同時に放す。
    ロックの待ちが `_LOCK_TIMEOUT_MS` を超えたら、本体を動かさず `psycopg.errors.LockNotAvailable` を送出する。本体の間は DB 接続を 1 本占有するので、待機や外部通信は `with` の外で行う。
    """
    _check_job(job)
    if getattr(_tls, "held", None) is not None:
        raise RuntimeError("復旧ジョブのロックは入れ子にできません")
    _ensure()
    with _connect() as conn:
        _bound_lock_wait(conn)
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(job),))
        held = _Held(job, conn)
        _tls.held = held
        try:
            yield
        finally:
            _tls.held = None
        # SQL が失敗したトランザクションの COMMIT は、エラーにならずロールバックされる。保存できたと誤認させない。
        if held.failed:
            raise RuntimeError("復旧状態の DB 操作に失敗したため、保存を取り消しました")


def load(job: str) -> dict:
    """状態を返す。空の辞書は未登録のときだけ。`locked(job)` の外では、コミット済みの値を単発で読む。"""
    _check_job(job)
    sql, args = "SELECT state FROM recovery_jobs WHERE job=%s", (job,)
    held = _held(job)
    if held is not None:
        row = _execute(held, sql, args).fetchone()
    else:
        _ensure()
        with _connect() as conn:
            _bound_lock_wait(conn)
            row = conn.execute(sql, args).fetchone()
    return {} if row is None else row["state"]


def save(job: str, data: dict) -> None:
    """状態を丸ごと置き換える。同じスレッドの `locked(job)` の中でだけ使える。"""
    _check_job(job)
    held = _held(job)
    if held is None:
        raise RuntimeError("復旧状態の保存は、同じジョブの locked の中でだけ行えます")
    if not isinstance(data, dict) or not data:
        raise ValueError("復旧状態は空でない辞書で渡してください")
    # NaN を DB に拒ませると、エラーの文脈に状態の中身が載る。
    state = json.dumps(data, allow_nan=False)
    _execute(held, "INSERT INTO recovery_jobs (job, state) VALUES (%s, %s::jsonb) "
                   "ON CONFLICT (job) DO UPDATE SET state=EXCLUDED.state", (job, state))
