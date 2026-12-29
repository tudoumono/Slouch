"""取り込みの記録（ingest run）の `extraction_snapshot.flags` を読む側の解析。DB は読まない（警告の組み立ては `ingest/run_flags.py`）。"""
from __future__ import annotations


def flags_of(run: dict | None) -> list:
    """記録の flags。記録・`extraction_snapshot`・flags が無いか、想定の型でなければ空リスト。"""
    snap = (run or {}).get("extraction_snapshot")
    flags = snap.get("flags") if isinstance(snap, dict) else None
    return flags if isinstance(flags, list) else []


def blocked_docs(flags: list) -> dict:
    """blocked flag のうち文書名と理由があるものを `{doc: reason}` で返す。"""
    return {f["doc"]: f["reason"] for f in flags
            if isinstance(f, dict) and f.get("action") == "blocked"
            and isinstance(f.get("doc"), str) and f.get("reason")}
