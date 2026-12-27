"""取り込みの run から Infinity へ送るときに、回復待ちの永続ジョブの識別子を接続設定へ載せる。

守ること: 載せるのは取り込みの run のスレッドだけ（検索・チャット・画面からの確認は回復を待たせない）。
守ること: 識別子を決められないときは例外にする（別の識別子で待つと、上限の数え直しになる）。
守ること: 中断の続きの run は、始めたときと違う宛先・次元では送らない（再開は設定を読み直すので、止まっている間の変更がそのまま効いてしまう）。
守ること: 続きの run の設定と許可は、送信の門番に任せずここで確かめる（門番で拒まれると、ジョブが復旧の失敗として記録される）。
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable

from .. import embedding_choice
from . import background

_log = logging.getLogger("sherpa")

KEY = "_recovery_job"
RESTARTED = "recovery_restarted"   # 管理者が次元を変えて再開した回の `extraction_snapshot` に付く印（`resume_control`）
_LOOKBACK = 8   # 1 回目に読む run の数（足りなければ倍にする）
_TARGET = "target"   # 復旧の状態に足す、宛先と指定の次元の照合用のハッシュ（接続先そのものは保存しない）
_TARGET_DIM = "target_dim"   # 実際の次元。測れていないときは比べないので、ハッシュに混ぜない（測れたら控えに足す）


class RecoveryTargetChanged(RuntimeError):
    """中断した取り込みの続きで、埋め込みの宛先・次元が始めたときと違うか、今の設定で送ってよいと確かめられない。
    この回は中断として記録しないので、次の「更新」は独立の取り込みになる。
    """


def _continuable(run: dict) -> bool:
    """「更新」が続きになる操作の run か。"""
    from .resume import RESUMABLE_OPS
    return (run.get("extraction_snapshot") or {}).get("op") in RESUMABLE_OPS - {"delete"}


def _interrupted(run: dict) -> bool:
    return run["status"] == "failed" and (run.get("extraction_snapshot") or {}).get("interrupted") is True


def _restarted(run: dict) -> bool:
    return (run.get("extraction_snapshot") or {}).get(RESTARTED) is True


def job_of(world: str, run_id: int) -> str:
    """run の識別子 `ingest:<run_id>`。再開は新しい run になるので、直前まで続く中断した run の最初の番号を使う。
    管理者が次元を変えて再開した run より前へはさかのぼらない（前の次元の控えと照合すると、必ず止まる）。
    """
    from .. import store
    limit = _LOOKBACK
    while True:
        rows = store.list_ingest_runs(world, limit=limit)   # 新しい順
        complete = len(rows) < limit
        current = next((r for r in rows if r["id"] == run_id), None)
        if current is None and complete:
            raise LookupError(f"取り込みの記録が見つかりません: world={world} run_id={run_id}")
        if current is not None:
            origin = run_id
            if not _continuable(current) or _restarted(current):
                return f"ingest:{origin}"
            for row in (r for r in rows if r["id"] < run_id):
                if not (_interrupted(row) and _continuable(row)):
                    return f"ingest:{origin}"
                origin = row["id"]
                if _restarted(row):
                    return f"ingest:{origin}"
            if complete:
                return f"ingest:{origin}"
        limit *= 2


def _target_hash(ec: dict) -> str:
    return hashlib.sha256(json.dumps([ec.get(key) for key in ("provider", "url", "model", "requested_dim")]).encode()).hexdigest()


def _check_target(job: str, ec: dict, *, pin: bool) -> None:
    """ジョブを始めたときの宛先・次元と違えば `RecoveryTargetChanged`。控えが無ければ、`pin` のときだけ今の宛先を控える。
    次元を測る前に控えた宛先には、同じ宛先で測れた次元を後から足す（足さないと、続きで次元の違いを見つけられない）。
    """
    from .. import recovery_store
    target = _target_hash(ec)
    with recovery_store.locked(job):
        data = recovery_store.load(job)
        saved = data.get(_TARGET)
        dims = data.get(_TARGET_DIM), ec.get("dim")
        if pin and (saved is None or (saved == target and dims[0] is None and dims[1] is not None)):
            recovery_store.save(job, {**data, _TARGET: target, _TARGET_DIM: dims[1]})
    if saved is None:
        return
    if saved != target or (None not in dims and dims[0] != dims[1]):
        _log.warning("中断した取り込みの続きで埋め込みの宛先か次元が変わっていたため、送らずに止めました。"
                     "今の設定で送るには、この回が終わってから「更新」を押してください: job=%s", job)
        raise RecoveryTargetChanged("埋め込みの宛先か次元が、中断した取り込みを始めたときと違います")


def _check_allowed(job: str, ec: dict) -> None:
    """設定を読み直し、`ec` が今の設定と同じで、登録・用途・許可リスト・鍵もそろっていることを確かめる。だめなら、復旧の状態を変えずに `RecoveryTargetChanged`。"""
    from .. import embed_infinity, infinity_checks, infinity_keys
    from .. import infinity_recovery_probe as probe
    try:
        reason = probe._target_fault(ec)
        if reason is None:
            system = infinity_checks.fresh_settings(connect_timeout=probe._SETTINGS_TIMEOUT,
                                                    statement_timeout_ms=probe._SETTINGS_TIMEOUT * 1000)
            if system is None:
                reason = "settings_unavailable"
            else:
                embed_infinity.require_allowed(system, ec["url"], ec["model"])
                infinity_keys.endpoint(system, ec["url"])
    except probe.SEND_FAILURES as exc:   # 例外の文言は接続先を含みうるので、型の名前だけを残す
        reason = type(exc).__name__
    if reason is not None:
        _log.warning("中断した取り込みの続きを今の設定で送ってよいと確かめられないため、送らずに止めました。"
                     "接続先の登録・許可・鍵を確かめ、この回が終わってから「更新」を押してください: job=%s reason=%s", job, reason)
        raise RecoveryTargetChanged("中断した取り込みの続きを、今の設定で送ってよいと確かめられません")


def attach(world: str, ec: dict | None) -> dict | None:
    """取り込みの run の中で Infinity へ送る設定なら、識別子を載せた写しを返す。ほかはそのまま返す。
    Infinity で始めた取り込みの続きなら、今の設定が別の提供元でも宛先を照合する。続きを Infinity へ送るなら、設定と許可も確かめる。
    """
    run_id = background.active_run_id()
    if run_id is None or ec is None or embedding_choice.deferred():
        return ec
    infinity = ec.get("provider") == "infinity"
    try:
        job = job_of(world, run_id)
    except LookupError:
        if infinity:
            raise
        return ec
    _check_target(job, ec, pin=infinity)
    if infinity and job != f"ingest:{run_id}":
        _check_allowed(job, ec)
    return {**ec, KEY: job} if infinity else ec


def check_before_send(world: str, target: Callable[[], dict | None]) -> None:
    """続きの run で、Infinity 以外へ最初の 1 件（次元を測る決まった文を含む）を送る前に宛先を照合する。違えば `RecoveryTargetChanged`。
    `target` は今の宛先を送らずに返す関数（送る宛先が無ければ None）。続きでない run では呼ばず、設定の解決の失敗を増やさない。
    """
    run_id = background.active_run_id()
    if run_id is None:
        return
    try:
        job = job_of(world, run_id)
    except LookupError:   # `attach` と同じく、Infinity へ送らない run は記録が無くても止めない
        return
    if job == f"ingest:{run_id}":
        return
    ec = target()
    if ec is not None:
        _check_target(job, ec, pin=False)


def dimension(world: str, ec: dict) -> int | None:
    """取り込みの run で、Infinity の接続先 `ec`（次元なし）へ決まった短い文を 1 件送って次元を測る。測れなければ None。
    宛先の照合を済ませてから送り、一時的な障害では資料の送信と同じジョブの待ちと上限に従う。
    """
    from .. import embed_request
    from ..es import checkpoints
    try:
        bound = attach(world, ec)
    except LookupError:   # ジョブを決められないまま送ると、上限の外で送ることになる
        _log.warning("取り込みの記録が見つからないため、Infinity の次元を測りません: world=%s", world)
        return None
    with checkpoints.watch_recovery(bound):
        vectors, _failure = embed_request.reach_with_failure(["dimension probe"], bound)
    dim = len(vectors[0]) if vectors else None
    requested = ec.get("requested_dim")
    return dim if not requested or dim == requested else None


def detach(ec: dict) -> dict:
    """回復を待たずに送るための、識別子を外した写し。"""
    return {k: v for k, v in ec.items() if k != KEY}


def active(ec: dict | None) -> bool:
    return ec is not None and KEY in ec
