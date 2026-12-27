"""`_recovery_job` の付いた Infinity への送信。一時的な障害では、同じジョブの送信をすべて止め、1 つのスレッドだけが間隔を空けて復旧を確かめる。

守ること: ジョブの錠（`locked`）は状態の読み書きの間だけ持ち、送信・確認・待ちの間は持たない。
守ること: 状態を読めない・書けないときは送らない（従来の再送へ切り替えない）。
守ること: OCR のジョブ（`ocr:`）は公開の共有ロックを持ったまま呼ぶので、待たない。確認の時刻は保存済みなので、未完で返して次の呼び出しに任せる。
"""
from __future__ import annotations

import time
import uuid

import psycopg

from . import embed_infinity, embed_request, llm_hosts, metering
from . import infinity_recovery_policy as policy
from . import infinity_recovery_probe as probe
from .recovery_store import load, locked, save

_STOP_CHECK_SECONDS = 1.0  # 待っている間に停止要求を確かめる間隔
_BUSY_POLL_SECONDS = 2.0
_NO_WAIT_PREFIX = "ocr:"
# 保存先の失敗と、保存形が壊れているときの失敗
_STORE_FAILURES = (psycopg.Error, OSError, LookupError, RuntimeError, TypeError, ValueError)


def _now() -> float:
    return time.time()


def _monotonic() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def status(job: str) -> dict:
    """復旧の状態（`infinity_recovery_policy.view`）。障害の記録が無ければ空。"""
    with locked(job):
        return policy.view(policy.refresh(load(job) or {}, _now()))


def request_manual_retry(job: str) -> bool:
    """手動待ちのジョブに、復旧の確認を 1 回だけ許す。受け付ければ True。確認と送信は、そのジョブの次の送信が行う。
    手動待ちでない（認証の失敗などの `failed`・受付済みを含む）・直前に受け付けたばかりなら、何も変えずに False。保存の失敗は送出する。
    守ること: 管理者の明示的な操作からだけ呼ぶ。自動の処理から呼ぶと、上限が意味を失う。
    """
    with locked(job):
        now = _now()
        # 待機のまま上限を過ぎたジョブも、次の送信を待たずに受け付ける
        data = policy.allow_manual_check(policy.refresh(load(job) or {}, now), now)
        if data is None:
            return False
        save(job, data)
    _log_state(job, data)
    return True


def send(texts: list, c: dict, deadline: float | None = None) -> list | None:
    """1 バッチを送る。一時的な障害なら復旧を待って送り直し、手動待ち・復旧の失敗になれば元の障害を残して None。
    OCR のジョブは復旧を待たず、確認の時刻より前・ほかが確認中・確認の失敗でも、元の障害を残して None。
    `deadline`（`time.monotonic()` の絶対時刻）は 1 回の送信の待ち時間として使い、復旧を待つ時間は含めない。
    `_timeout_sink` が立っている待ち時間切れでは、復旧を確かめてから印を足して None で返す（呼び出し側が件数を減らして送り直す）。
    切り分けの送信（`_probing`）の送り直しは、切り分けの残りから数える（最初の 1 回は呼び出し元が数え済み）。通常の送信と復旧の確認は数えない。
    失敗は、この呼び出しの元の障害に直近の失敗（`EmbedFailure.last`）を添えて伝える。
    """
    job = c["_recovery_job"]
    timeout = embed_request.request_timeout(c)
    if deadline is not None:
        timeout = min(timeout, int(deadline - time.monotonic()))
        if timeout < 1:
            embed_request._note_failure(embed_request.EmbedFailure("deadline"))
            return None
    sink = embed_request._timeout_sink.get()
    isolation = embed_request._isolation.get() if embed_request._probing.get() else None
    first: embed_request.EmbedFailure | None = None
    shrink = None
    try:
        while True:
            data = _enter(job, c)
            if not policy.is_open(data):
                embed_request._note_failure(first or policy.origin_of(data))
                return None
            if shrink is None and sink is not None and len(texts) > data.get("batch_limit", len(texts)):
                shrink = sink
            if shrink is not None:
                shrink.append(True)
                return None
            embed_request.check_send()
            if first is not None and isolation is not None and not isolation.take():
                embed_request._note_failure(first)
                return None
            try:
                return embed_infinity.send(texts, c, timeout)
            except probe.SEND_FAILURES as exc:
                if not isinstance(exc, llm_hosts.PreflightRejected):
                    metering.acc_add(None)  # 失敗した試行も物理送信として数える
                failure = probe.transient_failure(exc)
                if failure is None:
                    embed_request._log_embed_failure(c, exc, first)
                    return None
            first = failure if first is None else first.then(failure)
            timed_out = failure.kind == "timeout" and sink is not None
            _report(job, policy.generation(data), failure,
                    batch_limit=max(1, len(texts) // 2) if timed_out and not _may_wait(job) else None)
            if timed_out:
                shrink = sink
            elif isolation is not None and isolation.exhausted:  # 送り直せないのに復旧を長く待たない
                embed_request._note_failure(first)
                return None
    except _STORE_FAILURES as exc:  # 止まっているかを確かめられなければ送らない
        embed_request._log_embed_failure(c, exc, first)
        return None


def _may_wait(job: str) -> bool:
    return not job.startswith(_NO_WAIT_PREFIX)


def _report(job: str, generation: int, failure: embed_request.EmbedFailure, batch_limit: int | None = None) -> None:
    """一時的な障害を記録し、このジョブの送信を止める。同じ世代のほかの送信が先に記録していれば何もしない。
    `batch_limit` は次の呼び出しで 1 回に送る件数の上限。待たずに返すジョブでは、残さないと同じ件数で待ち時間切れを繰り返す。
    """
    with locked(job):
        data = load(job) or {}
        if not policy.is_open(data) or policy.generation(data) != generation:
            return
        data = policy.begin(data, failure, _now())
        if batch_limit is not None:
            data["batch_limit"] = batch_limit
        save(job, data)
    _log_state(job, data)


def _enter(job: str, c: dict) -> dict:
    """送ってよくなるか、人の対応待ちになるまで待ち、そのときの状態を返す。確認の時刻が来たら、最初に着いたスレッドだけが確認する。
    待たないジョブでは、待つ代わりに `waiting` のまま返す。確認は 1 回の呼び出しで多くても 1 回。
    """
    while True:
        embed_request.check_send()
        token = uuid.uuid4().hex
        with locked(job):
            loaded, now = load(job) or {}, _now()
            data = policy.refresh(loaded, now)
            action = policy.action(data, now)
            if action == "lost":
                data = policy.reserve(data, now)
            elif action == "probe":
                data = policy.claim(data, token, now)
            if data is not loaded:
                save(job, data)
        if loaded.get("state") == policy.WAITING and data["state"] == policy.MANUAL:
            _log_state(job, data)
        if action in ("open", "blocked"):
            return data
        if action == "probe":
            _probe(job, c, token)
        elif not _may_wait(job):
            return data
        elif action == "wait":
            _pause(data["next_at"] - now)
        elif action == "busy":
            _pause(_BUSY_POLL_SECONDS)


def _probe(job: str, c: dict, token: str) -> None:
    try:
        verdict, reason = probe.check(c)
    except embed_request.SendCancelled:
        _release(job, token)
        raise
    with locked(job):
        data = load(job) or {}
        if data.get("claim") != token:
            return  # 期限を過ぎてほかが引き継いだ。この結果では状態を変えない
        data = policy.settle(data, verdict, reason, _now())
        save(job, data)
    _log_state(job, data)


def _release(job: str, token: str) -> None:
    """停止要求で送らなかった確認を返す。返せなくても停止要求を優先し、受け持ちは期限切れに任せる。"""
    try:
        with locked(job):
            data = load(job) or {}
            if data.get("claim") == token:
                save(job, policy.release(data))
    except _STORE_FAILURES as exc:
        embed_request._log.warning("infinity recovery: release failed: job=%s error_type=%s", job, type(exc).__name__)


def _pause(seconds: float) -> None:
    until = _monotonic() + seconds
    while (rest := until - _monotonic()) > 0:
        embed_request.check_send()
        _sleep(min(rest, _STOP_CHECK_SECONDS))


def _log_state(job: str, data: dict) -> None:
    embed_request._log.warning(
        "infinity recovery: job=%s state=%s reason=%s last_reason=%s consecutive=%s total_checks=%s wait_seconds=%s resumes=%s limit=%s",
        job, data["state"], data["reason"], data.get("last_reason"), data["consecutive"], data.get("total_checks", 0),
        data.get("wait_seconds", 0), policy.generation(data), data.get("limit"))
