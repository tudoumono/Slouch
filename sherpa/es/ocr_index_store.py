"""公開中の物理索引への OCR の断片の差分の追記・削除と、件数の印（`_meta.doc_count`）の更新。
守ること: 索引を複製しない。OCR 由来の目印と ID の接頭辞を持つ断片だけを書き・消す。件数の印を合わせずに終えない（合わないと全体の再索引が走る）。
"""
from __future__ import annotations

from dataclasses import dataclass

from . import base, bulk, doc_replace, indices, ocr_index_chunks, ocr_index_guard

# 書き始める前に `_meta` へ残す控え。途中で落ちて件数が合わなくなっても、OCR 以外の断片の数が控えと同じなら次の回が直せる
JOURNAL = "ocr_pending"


@dataclass(frozen=True)
class Target:
    """書き込み先の物理索引。`counted` は件数の印が実件数と同じか。"""
    name: str
    meta: dict
    body_count: int
    counted: bool


@dataclass(frozen=True)
class Existing:
    """この文書の OCR の断片の ID。`complete` は、ベクトルを持つ索引ならベクトルのある断片だけ。"""
    ids: frozenset
    complete: frozenset


def locate(world: str, content_sig: str) -> Target:
    """公開版と同じ署名の物理索引を 1 つに決め、件数の印が説明できる状態かを確かめる。"""
    targets = indices._alias_targets(world)
    if targets is None:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "es_unreachable")
    if len(targets) != 1:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_not_ready")
    name = targets[0]
    meta, failed = indices._index_meta_read(world, name)
    if failed or meta is None:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_unreadable")
    if meta.get("content_sig") != content_sig:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_stale")
    total, marked = _ocr_marked_counts(world, name)
    journal = meta.get(JOURNAL)
    counted = meta.get("doc_count") == total
    if not counted and not (isinstance(journal, dict) and journal.get("body") == total - marked):
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_count_mismatch")
    return Target(name, meta, total - marked, counted)


def _ocr_marked_counts(world: str, name: str) -> tuple[int, int]:
    total, marked = indices.count(world, name), indices.query_count(name, ocr_index_chunks.MARKED)
    if total is None or marked is None or marked > total:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "count_failed")
    return total, marked


def _own(rel: str, *, vectors: bool = False) -> dict:
    return {"bool": {"filter": [{"term": {"doc_id": rel}}, ocr_index_chunks.MARKED,
                                *([{"exists": {"field": "embedding"}}] if vectors else [])]}}


def body_texts(name: str, rel: str) -> list[str]:
    """この文書の OCR 以外の断片の本文（読むだけ）。"""
    query = {"bool": {"filter": [{"term": {"doc_id": rel}}], "must_not": [ocr_index_chunks.MARKED]}}
    texts: list = []

    def page(hits: list) -> bool:
        texts.extend((hit.get("_source") or {}).get("text") for hit in hits)
        return False

    _scroll(name, query, ["text"], page)
    return [text for text in texts if isinstance(text, str) and text]


def existing(name: str, rel: str, *, vectors: bool) -> Existing:
    ids = _ids(name, _own(rel))
    if any(not i.startswith(ocr_index_chunks.ID_PREFIX) for i in ids):
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "ocr_marker_conflict")
    return Existing(ids, _ids(name, _own(rel, vectors=True)) if vectors else ids)


def _ids(name: str, query: dict) -> frozenset:
    found: set = set()

    def page(hits: list) -> bool:
        found.update(hit["_id"] for hit in hits)
        return False

    _scroll(name, query, False, page)
    return frozenset(found)


def _scroll(name: str, query: dict, source, on_page) -> None:
    try:
        doc_replace._scroll_each(name, query, source, on_page)
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "search_failed") from exc


def apply(world: str, rel: str, target: Target, wanted: list[ocr_index_chunks.Chunk], vectors: dict, *,
          with_vectors: bool) -> int:
    """`wanted` だけがこの文書の OCR の断片として残るように書き、送ったバイト数を返す。`store.world_lock` の中で呼ぶ。
    ① 今ある断片と比べる ② 控えを残す ③ 無い分を書いて確かめる（だめなら書いた分だけ取り消す）④ 旧い断片を消す ⑤ 件数の印を合わせる
    `vectors` は `{断片の ID: ベクトル}`（書く分の全部がそろっていること）。
    """
    now = existing(target.name, rel, vectors=with_vectors)
    ids = frozenset(chunk.id for chunk in wanted)
    add = [chunk for chunk in wanted if chunk.id not in now.complete]
    old = sorted(now.ids - ids)
    if with_vectors and any(chunk.id not in vectors for chunk in add):
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_changed")
    if not add and not old and target.counted:
        return 0
    _write_meta(target.name, {**target.meta, JOURNAL: {"body": target.body_count}})
    sent = 0
    if add:
        try:
            sent = _add(target.name, add, vectors)
            _refresh(target.name)
            _expect(target.name, rel, now.ids | ids, with_vectors, ids)
        except Exception as exc:
            _undo(world, target, sorted(ids - now.ids))
            if isinstance(exc, ocr_index_guard.Halt):
                raise
            overloaded = base.overloaded(exc)
            state = ocr_index_guard.HELD if overloaded else ocr_index_guard.FAILED
            raise ocr_index_guard.Halt(state, bulk.OVERLOADED if overloaded else "bulk_failed") from exc
    if old and doc_replace._delete_old(target.name, old):
        # 新しい断片は入っている。旧い断片は次の回が差分として消すので、件数の印だけ今の実件数に合わせる
        _settle(world, target)
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "old_delete_failed", indexed=len(ids), bytes_added=sent)
    _settle(world, target)
    _expect(target.name, rel, ids, with_vectors, ids)
    if indices._alias_targets(world) != [target.name]:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "index_swapped")
    return sent


def _add(name: str, chunks: list[ocr_index_chunks.Chunk], vectors: dict) -> int:
    payloads = bulk._bulk_batches([chunk.id for chunk in chunks], [chunk.body for chunk in chunks],
                                  {i: vectors[chunk.id] for i, chunk in enumerate(chunks) if chunk.id in vectors})
    sent = 0
    for payload in payloads:
        result = base._req("POST", f"/{name}/_bulk", payload, ndjson=True)
        if bulk.overloaded_items(result):
            raise ocr_index_guard.Halt(ocr_index_guard.HELD, bulk.OVERLOADED)
        if not indices.complete_response(result) or result.get("errors") is not False:
            raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "bulk_errors")
        sent += len(payload.encode("utf-8"))
    return sent


def _expect(name: str, rel: str, ids: frozenset, with_vectors: bool, embedded: frozenset) -> None:
    """この文書の OCR の断片が `ids` とちょうど同じで、`embedded` の全部にベクトルがあるか。"""
    found = existing(name, rel, vectors=with_vectors)
    if found.ids != ids or not embedded <= found.complete:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "verify_failed")


def _undo(world: str, target: Target, ids: list[str]) -> None:
    """この回が足した断片だけを取り消す。控えは残す（応答の届かなかった書き込みが後から効いても、次の回が件数を直せる）。"""
    if ids and doc_replace._delete_old(target.name, ids):
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "rollback_incomplete")
    _settle(world, target, keep_journal=True)


def _refresh(name: str) -> None:
    if not indices.complete_response(base._req("POST", f"/{name}/_refresh")):
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "refresh_failed")


def _settle(world: str, target: Target, *, keep_journal: bool = False) -> None:
    """OCR 以外の断片の数が書く前と同じだと確かめてから、件数の印を今の実件数にする。"""
    try:
        _refresh(target.name)
    except ocr_index_guard.Halt:
        raise
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "refresh_failed") from exc
    total, marked = _ocr_marked_counts(world, target.name)
    if total - marked != target.body_count:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "body_count_changed")
    meta = {key: value for key, value in target.meta.items() if key != JOURNAL}
    _write_meta(target.name, {**meta, "doc_count": total,
                              **({JOURNAL: {"body": target.body_count}} if keep_journal else {})})


def _write_meta(name: str, meta: dict) -> None:
    """`_meta` は丸ごと置き換わるので、読んだ全部の欄を渡すこと。"""
    try:
        reply = base._req("PUT", f"/{name}/_mapping", {"_meta": meta})
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "meta_update_failed") from exc
    if not isinstance(reply, dict) or reply.get("acknowledged") is not True:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "meta_update_failed")
