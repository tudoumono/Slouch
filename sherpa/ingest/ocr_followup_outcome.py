"""OCR の後追い 1 件の結果から、次の状態を決める（DB・通信には触れない）。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MAX_ATTEMPTS = 3               # 失敗した文書を自動で送り直す上限（最初の回を含む）
MAX_WAITS = 10                 # Infinity の復旧待ち・一時的な障害の確かめ直し・公開待ちを含めた上限。超えたら管理者の再開を待つ
RETRY_DELAYS_SEC = (300, 1800)
TRANSIENT_DELAYS_SEC = (60, 300, 900, 1800, 3600)
MIN_WAIT_SEC = 60
RECHECK_SEC = 60
HELD_STREAK = 2                # 反映できた文書を挟まずにこの数だけ保留が続いたら、文書ではなく環境の障害とみなす
# その文書だけの事情による保留。ここに無い理由（空きの不足・ES の過負荷・埋め込みの失敗など）は、ほかの文書でも起きうる
DOCUMENT_REASONS = frozenset({
    "sensitive_source", "source_changed", "derived_mismatch", "ocr_not_published", "source_not_in_publication",
    "source_unreadable", "ocr_marker_conflict", "embedding_result_unknown", "path_excluded"})
# 索引が書き込みを受け付けない失敗。どの文書でも埋め込みに課金した後で同じ所で止まるので、ほかの文書へ進まない手動待ちにする。
# 書き込みの失敗は取り消しの失敗で上書きされうるので、取り消し・反映の失敗も含める。
# 断片ごとの拒否（bulk_errors）と照合の不一致（verify_failed）は、その文書だけでも起きるので入れない
WRITE_FAILURES = frozenset({
    "bulk_failed", "meta_update_failed", "refresh_failed", "rollback_incomplete", "old_delete_failed"})

_STATES = frozenset({"done", "held", "failed", "stale"})
_CODE_RE = re.compile(r"[A-Za-z0-9_.:-]{1,80}")


@dataclass(frozen=True)
class Outcome:
    """`store.ocr_followup.finish` に渡す値。"""
    status: str
    reason: str = ""
    next_at: float | None = None
    indexed: int = 0
    bytes_added: int = 0
    refund: bool = False
    saved_only: bool = False


def code(reason: Any) -> str:
    """理由は符号だけを残す。文章には本文や接続先が混ざりうるため、保存も記録もしない。"""
    text = str(reason or "")
    return text if not text or _CODE_RE.fullmatch(text) else "unlisted_reason"


def ended(state: str, reason: str, *, sent: bool = False) -> dict[str, Any]:
    """`sent` は、有料の接続先へ送ったかもしれない（送っていないと言い切れない）回で真にする。"""
    return {"state": state, "reason": code(reason), "indexed": 0, "bytes_added": 0, "recheck": False, "sent": sent}


def checked(result: Any) -> dict[str, Any]:
    """`sync_document` の戻り値を確かめる。形が違えば成功と見なさない。"""
    if not isinstance(result, dict) or result.get("state") not in _STATES or any(
            type(result.get(name)) is not int for name in ("indexed", "bytes_added")):
        return ended("failed", "invalid_result", sent=True)
    return {"state": result["state"], "reason": code(result.get("reason")),
            "indexed": max(0, result["indexed"]), "bytes_added": max(0, result["bytes_added"]),
            "recheck": result.get("recheck") is True, "sent": bool(result.get("sent"))}


def decide(result: dict[str, Any], recovery: dict[str, Any], *, attempts: int, now: float) -> Outcome:
    """`result` は `checked`・`ended` の値、`recovery` は `infinity_recovery.status` の値（無ければ空）。"""
    counts = {"indexed": result["indexed"], "bytes_added": result["bytes_added"]}
    if result["state"] == "done":
        return Outcome("done", result["reason"], **counts)
    if result["state"] == "failed" and result["reason"] in WRITE_FAILURES:
        # 接続先の復旧の状態より先に見る。そちらが failed だと、索引に書けないまま次の文書へ進む
        return Outcome("manual", result["reason"], **counts)
    found, why = recovery.get("state"), code(recovery.get("reason")) or result["reason"]
    if found in ("manual", "failed"):
        return Outcome(found, why, **counts)
    if found == "waiting":
        if attempts >= MAX_WAITS:
            return Outcome("manual", "wait_limit", **counts)
        return Outcome("waiting", why, next_at=max(float(recovery.get("next_at") or 0), now + MIN_WAIT_SEC),
                       saved_only=result["sent"], **counts)
    if result["state"] == "held" and result["recheck"]:
        # 保留にすると障害の間に次の文書も同じ理由で止まるので、上限の後もほかの文書へ進まない手動待ちにする
        if attempts >= MAX_WAITS:
            return Outcome("manual", result["reason"], **counts)
        return Outcome("waiting", result["reason"], next_at=now + _delay(TRANSIENT_DELAYS_SEC, attempts),
                       saved_only=result["sent"], **counts)
    if result["state"] == "held" and result["reason"] == "ocr_not_published" and attempts < MAX_WAITS:
        # 反映の途中で公開待ちに変わった文書。保留にすると、同じ中身で公開し直されたときに照合で拾われない。
        # 公開が済むまでは `store.ocr_followup.claim` が取らない。ほかの文書を止めないよう waiting にはしない
        return Outcome("pending", result["reason"], next_at=now + RECHECK_SEC, saved_only=result["sent"], **counts)
    if result["state"] == "held":
        return Outcome("held", result["reason"], **counts)
    if result["state"] == "stale" and result["reason"] == "path_excluded" and not result["sent"]:
        # 除外の設定は時間を置いても変わらない。失敗に数えず、照合し直した後の新しい世代に任せる
        return Outcome("held", result["reason"], **counts)
    if attempts >= MAX_ATTEMPTS:
        return Outcome("failed", result["reason"] or result["state"], **counts)
    return Outcome("pending", result["reason"] or result["state"], next_at=now + _delay(RETRY_DELAYS_SEC, attempts),
                   saved_only=result["sent"], **counts)


def _delay(delays: tuple[int, ...], attempts: int) -> int:
    return delays[min(max(attempts, 1), len(delays)) - 1]


def refused(reason: str, *, now: float) -> Outcome:
    """送る前の確認で止めた文書。公開が動いた文書は次の照合に任せ、ほかは再構築か管理者の再開まで送らない。"""
    if reason == "publication_changed":
        return Outcome("pending", reason, next_at=now + RECHECK_SEC, refund=True)
    return Outcome("held", reason, refund=True)


def released(reason: str, *, sent: bool = False) -> Outcome:
    """停止要求などで結果が出る前に終えた文書を、回数に数えず待ちへ戻す。"""
    return Outcome("pending", reason, refund=True, saved_only=sent)
