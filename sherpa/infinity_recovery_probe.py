"""Infinity の復旧の確認 1 回分。今の設定を読み直して送り先が変わっていないことを確かめ、決まった短い文を 1 件だけ送る。

守ること: 資料の文は送らない。待てば直ると言える失敗だけを一時的とし、分からないものは自動で続けない。
"""
from __future__ import annotations

import http.client
import urllib.error

import psycopg

from . import embed_config, embed_infinity, embed_request, infinity, infinity_checks, llm_hosts, metering
from .infinity_recovery_policy import Verdict, reason_of

PROBE_TEXT = "recovery probe"
_PROBE_TIMEOUT = 30
_SETTINGS_TIMEOUT = 5
# 設定の読み直しと送信で起こりうる失敗。停止要求（`SendCancelled`）と、ここに無い型（実装の誤り）は握らずに通す
SEND_FAILURES = (OSError, http.client.HTTPException, psycopg.Error, infinity.InfinityError, llm_hosts.PreflightRejected,
                 LookupError, RuntimeError, TypeError, ValueError)


def transient_failure(exc: Exception) -> embed_request.EmbedFailure | None:
    """待てば直りうる失敗（通信・待ち時間切れ・429・一時的な 5xx）なら、その分類。ほかは None。"""
    if isinstance(exc, embed_infinity.UnrecoverableTransport) or not embed_request._is_retryable(exc):
        return None
    if isinstance(exc, urllib.error.HTTPError):
        return embed_request.EmbedFailure("http", status=exc.code, error_type=type(exc).__name__)
    return embed_request.EmbedFailure("timeout" if embed_request.is_timeout(exc) else "error", error_type=type(exc).__name__)


def check(c: dict) -> tuple[Verdict, str | None]:
    """`(結果, 理由)`。停止要求（`SendCancelled`）はそのまま通す。"""
    # 確認の失敗を呼び出し元の受け皿に残すと、元の障害や、再開した後の別の失敗と取り違える
    token = embed_request._failure_sink.set([])
    try:
        fault = _target_fault(c)
        if fault:
            return "fatal", fault
        # 登録・用途・許可リスト・鍵は `send` が送る直前にもう一度読み直し、応答のモデルと次元も確かめる
        embed_infinity.send([PROBE_TEXT], c, min(embed_request.request_timeout(c), _PROBE_TIMEOUT))
        return "ok", None
    except SEND_FAILURES as exc:
        if not isinstance(exc, llm_hosts.PreflightRejected):
            metering.acc_add(None)
        failure = transient_failure(exc)
        return ("transient", reason_of(failure)) if failure else ("fatal", _fatal_reason(exc))
    finally:
        embed_request._failure_sink.reset(token)


def _target_fault(c: dict) -> str | None:
    """今の設定で決まる送り先が、この処理を始めたときの `c` と違えばその理由。"""
    system = infinity_checks.fresh_settings(connect_timeout=_SETTINGS_TIMEOUT,
                                            statement_timeout_ms=_SETTINGS_TIMEOUT * 1000)
    if system is None:
        return "settings_unavailable"
    current = embed_config.cfg(system_settings=system, probe=False, index_dim=c.get("dim"))
    if current is None:
        return "embedding_not_configured"
    if any(current.get(key) != c.get(key) for key in ("provider", "url", "model")):
        return "target_changed"
    dims = current.get("dim"), c.get("dim")
    if current.get("requested_dim") != c.get("requested_dim") or (None not in dims and dims[0] != dims[1]):
        return "dimension_changed"
    return None


def _fatal_reason(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"http_{exc.code}"
    if isinstance(exc, llm_hosts.PreflightRejected):
        return "preflight_rejected"
    if isinstance(exc, infinity.InfinityError):
        return f"response_{exc.kind}"
    if isinstance(exc, embed_infinity.UnrecoverableTransport):
        return "transport_unrecoverable"
    return "unknown"
