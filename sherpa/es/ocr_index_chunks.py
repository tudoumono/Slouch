"""OCR の断片の検証と、索引に入れる形（安定した ID・本文・出典）への組み立て。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from . import ocr_index_guard

# OCR 由来の断片の目印（既存の keyword 欄 `extraction_method` の値）。消してよいのは、この目印と ID の接頭辞の両方を持つ断片だけ
METHOD = "ocr_text"
MARKED = {"term": {"extraction_method": METHOD}}
ID_PREFIX = "ocrchunk:"


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    body: dict


def build_ocr_chunks(world: str, rel: str, *, body_texts: list, published_hash: str, content_sig: str) -> list[Chunk]:
    """公開済みの OCR の断片を組み立てる。`body_texts` は既に索引にある本文（重複を省くために渡すだけで変えない）。"""
    from ..ingest import ocr_chunks

    try:
        items = ocr_chunks.build_chunks(world, rel, body_texts=body_texts)
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "ocr_chunks_failed") from exc
    if not isinstance(items, list) or not all(_valid(item) for item in items):
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "ocr_chunks_invalid")
    if any(ocr_index_guard.bare_hash(item["publication_hash"]) != published_hash for item in items):
        raise ocr_index_guard.Halt(ocr_index_guard.STALE, "publication_changed")
    if not items:
        return []
    meta = _document_meta(world, rel, content_sig)
    chunks = [Chunk(_chunk_id(rel, item), item["text"], _body(meta, item)) for item in items]
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "ocr_chunks_invalid")
    return chunks


def _valid(item) -> bool:
    if not isinstance(item, dict):
        return False
    text, chunk_id, digest = item.get("text"), item.get("chunk_id"), item.get("publication_hash")
    if not all(isinstance(value, str) and value.strip() for value in (text, chunk_id, digest)):
        return False
    page = item.get("page")
    return (page is None or (type(page) is int and page >= 1)) and _valid_image(item.get("image"))


def _valid_image(image) -> bool:
    """出典は検索結果に出るので、サーバー上の絶対パスや外へ出る参照を入れない。"""
    if image is None:
        return True
    if not isinstance(image, str) or not image.strip():
        return False
    path = PurePosixPath(image.replace("\\", "/"))
    return not path.is_absolute() and ".." not in path.parts


def _chunk_id(rel: str, item: dict) -> str:
    """同じ公開の同じ断片は何度入れても同じ ID になり、公開か中身が変われば別の ID になる。"""
    key = [rel, ocr_index_guard.bare_hash(item["publication_hash"]), item["chunk_id"], item.get("page"), item.get("image"),
           item["text"]]
    return ID_PREFIX + hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()


def _document_meta(world: str, rel: str, content_sig: str) -> dict:
    """範囲・層・重要度の絞り込みが、同じ文書の通常の断片と同じに効くための欄。"""
    from .. import scope_infer, worlds
    from ..ingest import importance
    from . import doc_chunks

    root = worlds.world_dir(world)
    marks = importance.resolve_for_world(world, root=root, sig=content_sig) if root else {}
    # OCR の対象（Office・PDF・画像）は `corpus_docs` でもすべて branch=office。変換結果の無い画像も載せるため一覧からは引かない
    return {"doc_id": rel, "ext": Path(rel).suffix.lower(), "branch": "office",
            "top_scope": scope_infer.rel_scope_meta(rel).get("top_scope"), "scopes": doc_chunks._scopes(rel),
            **(importance.public_fields(marks.get(rel)) if marks else {})}


def _body(meta: dict, item: dict) -> dict:
    locator = {"page": item.get("page"), "image": item.get("image"), "publication_hash": item["publication_hash"]}
    return {**meta, "text": item["text"], "extraction_method": METHOD, "chunk_id": item["chunk_id"],
            "locator": {key: value for key, value in locator.items() if value is not None}}
