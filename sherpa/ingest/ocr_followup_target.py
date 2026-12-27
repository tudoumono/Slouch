"""OCR の後追いの対象と、送ってよいかの確認（公開世代・原本・送信の許可・範囲）。原本は読むだけで書かない。"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from fastapi import HTTPException

from .. import store
from ..canonical_json import canonical_json
from ..publication import binding, sources, state
from ..store import ocr_documents, replace_rows
from ..store import ocr_followup as rows
from . import ocr_text_sync, text_kind


class NotReady(Exception):
    """今は後追いを進めない。`reason` は符号。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def job_id(generation: str, source_rel_path: str, publication_hash: str) -> str:
    raw = canonical_json([generation, source_rel_path, publication_hash]).encode("utf-8")
    return "ocr:" + hashlib.sha256(raw).hexdigest()


def registered_worlds() -> list[str]:
    """巡回する資料フォルダ。公開と送信の許可は、資料フォルダごとに `opened`・`check_sending` で確かめる。"""
    return [str(row["world_id"]) for row in store.list_worlds_db()]


def with_jobs(generation: str, published: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """公開が済んだ文書に仕事の識別を付ける。秘匿名の文書は対象にしない。"""
    return [{**doc, "job": job_id(generation, doc["source_rel_path"], doc["published_hash"])}
            for doc in published if not text_kind.is_sensitive_doc_id(doc["source_rel_path"])]


def is_excluded(source_rel_path: str) -> bool:
    """公開の状態によらず対象にしない文書（秘匿名）か。"""
    return text_kind.is_sensitive_doc_id(source_rel_path)


def published_document(world: str, generation: str, source_rel_path: str) -> dict[str, Any] | None:
    """その文書の今の公開と仕事の識別。公開が済んでいない・対象にしない文書は None。公開先を選んだ中で呼ぶ。
    None は消滅と公開待ちを区別しない。行を消してよいかは `store.ocr_followup.forget` が 1 つの SQL で決める。
    """
    current = ocr_documents.publication_state(world, source_rel_path)
    if current is None or current["published_seq"] != current["change_seq"] or not (
            current["published_hash"] and current["source_content_hash"]):
        return None
    return next(iter(with_jobs(generation, [current])), None)


def _ready(world: str) -> dict[str, Any]:
    data = state.read(world)
    if not data:
        raise NotReady("publication_missing")
    if data["busy"] or data["live"]["status"] != "ready":
        raise NotReady("publication_busy")
    return data


@contextmanager
def opened(world: str) -> Iterator[tuple[dict[str, Any], list[str]]]:
    """公開中の検索データを読み取りで固定し、その記録と、行を残す待機側の世代を渡す。更新・切り替え中は `NotReady`。"""
    live = _ready(world)["live"]
    with ExitStack() as stack:
        try:
            stack.enter_context(binding.bind(world, live))
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
            raise NotReady("publication_busy") from None
        latest = _ready(world)
        if latest["live"]["id"] != live["id"]:
            raise NotReady("publication_changed")
        standby = latest.get("standby")
        yield latest["live"], [standby["id"]] if standby else []


def sending_refusal(world: str, live: dict[str, Any]) -> str | None:
    """埋め込みの送信が許されない理由。公開先を選んだ中で呼ぶ。
    ベクトル付きで公開した索引は、接続先を使えないときに語句だけの反映へ落とさず止める。
    """
    from .. import embed_config

    if rows.embedding_deferred(world):
        return "embedding_deferred"
    saved = live["settings"]
    if saved.get("provider") and embed_config.cfg(probe=False, index_dim=saved.get("dimensions")) is None:
        return "embedding_not_allowed"
    return None


def check_sending(world: str, live: dict[str, Any]) -> None:
    """送信の許可と、取り込み・原本が公開時のままかを確かめる。通らなければ `NotReady`。`opened` の中で呼ぶ。"""
    registered = store.get_world_status_row(world)
    if not registered:
        raise NotReady("world_unregistered")
    if not live.get("sig") or registered["last_sig"] != live["sig"] or replace_rows.unfinished_state(world):
        raise NotReady("ingest_unfinished")
    reason = sending_refusal(world, live)
    if reason:
        raise NotReady(reason)
    # 原本の走査は重いので最後に行う
    if sources.excluded(world) is None:
        raise NotReady("source_unverified")


def document_refusal(world: str, row: dict[str, Any]) -> str | None:
    """その文書を送らない理由。原本・OCR の公開・派生の証跡が、行を作ったときと同じ中身でなければ送らない。"""
    rel = row["source_rel_path"]
    if text_kind.is_sensitive_doc_id(rel):
        return "sensitive_source"
    if not sources.document_available(world, rel):
        return "source_changed"
    current = ocr_documents.publication_state(world, rel)
    if current is None or current["published_seq"] != current["change_seq"] or (
            current["published_hash"], current["source_content_hash"]) != (
            row["publication_hash"], row["source_content_hash"]):
        return "publication_changed"
    if ocr_text_sync.current_content_hash(world, rel) != row["source_content_hash"]:
        return "derived_mismatch"
    return None
