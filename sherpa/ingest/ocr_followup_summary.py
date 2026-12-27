"""OCR の後追いの進み具合を、管理画面に返す形にまとめる（DB・通信には触れない）。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

# 手動待ちは全体を止めるので先に出す。保留・失敗は、進められる文書が無くなってから出す
_ORDER = ("manual", "running", "waiting", "pending", "held", "failed", "done")
# 再開操作が要らない保留。画面はこの理由のとき再開ボタンを隠すので、保留がこれだけのときに限って出す
_PATH_EXCLUDED = "path_excluded"


def empty(reason: str = "") -> dict[str, Any]:
    return {"state": "none", "reason": reason, "pending": 0, "failed": 0, "done": 0, "bytes_added": 0}


def summarize(groups: Iterable[dict[str, Any]], *, excluded: int, bytes_added: int, blocked: str | None) -> dict[str, Any]:
    """`groups` は `store.ocr_followup.tally` の値、`excluded` は行の無い文書のうち対象にしない（秘匿名の）数。
    `pending` は完了・失敗のほか全部（保留・手動待ちと、まだ行の無い公開済み文書を含む）。`blocked` は全体を止めている理由。
    """
    counts: Counter[str] = Counter()
    reasons: dict[str, str] = {}
    path_excluded = 0
    # 同じ状態に理由が複数あれば、文書の多い理由を出す
    for group in sorted(groups, key=lambda item: (-item["documents"], item["reason"] or "")):
        if group["status"] is None:
            counts["pending"] += max(0, group["documents"] - excluded)
            continue
        counts[group["status"]] += group["documents"]
        if group["status"] == "held" and group["reason"] == _PATH_EXCLUDED:
            path_excluded += group["documents"]
        elif group["reason"]:
            reasons.setdefault(group["status"], group["reason"])
    if not counts.total():
        return empty()
    # 理由が空の保留も再開操作の対象なので、混ざっていれば除外とは出さない（理由は空のまま）
    if path_excluded and path_excluded == counts["held"]:
        reasons["held"] = _PATH_EXCLUDED
    status = next(name for name in _ORDER if counts[name])
    pending = counts.total() - counts["done"] - counts["failed"]
    reason = reasons.get(status, "")
    if blocked and pending:
        status, reason = "held", blocked
    return {"state": status, "reason": reason, "pending": pending, "failed": counts["failed"], "done": counts["done"],
            "bytes_added": bytes_added}
