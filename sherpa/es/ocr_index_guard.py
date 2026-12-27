"""OCR の断片を索引へ入れてよいかの確かめ（公開版・原本・秘匿・除外・派生の世代・OCR の公開）。
守ること: 原本は読み取り専用で開く。確かめられないものを「問題なし」とみなさない。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

HELD = "held"
FAILED = "failed"
STALE = "stale"


class Halt(Exception):
    """索引への反映をここで止める理由。`reason` は決まった名前だけにする（本文・パス・接続先を入れない）。"""

    def __init__(self, state: str, reason: str, *, indexed: int = 0, bytes_added: int = 0):
        super().__init__(reason)
        self.state = state
        self.reason = reason
        self.indexed = indexed
        self.bytes_added = bytes_added


@dataclass(frozen=True)
class Snapshot:
    """確かめた時点の控え。書き込みの直前に取り直し、1 つでも違えば古い結果として捨てる。"""
    publication_id: str
    content_sig: str
    generation: str
    change_seq: int
    published_hash: str
    source_hash: str
    source_stat: tuple


def bare_hash(value) -> str:
    """`sha256:` の有無だけが違うハッシュを同じ値にする。"""
    return str(value or "").removeprefix("sha256:")


def check(world: str, rel: str, *, known: Snapshot | None = None) -> Snapshot:
    """今の状態を確かめて控えを返す。`known` を渡すと、それと違えば `stale` で止める（原本は変わっていなければ読み直さない）。"""
    _check_name(world, rel)
    record = _live_record(world)
    generation = _generation(world)
    document = _published_document(world, rel)
    source_hash = bare_hash(document["source_content_hash"])
    _check_evidence(world, rel, source_hash)
    source_stat = _check_source(world, rel, record, source_hash, known.source_stat if known else None)
    snapshot = Snapshot(record["id"], record["sig"], generation, int(document["change_seq"]),
                        bare_hash(document["published_hash"]), source_hash, source_stat)
    if known is not None and snapshot != known:
        raise Halt(STALE, "publication_changed")
    return snapshot


def require_space(world: str, chunks: list, dim: int | None, *, with_vectors: bool) -> None:
    """これから足す断片の実際の本文・件数・次元で、書き込み中の最大量が空きに収まるかを確かめる。

    索引とキャッシュが同じディスクか分からないので、増分と下限を 1 回ずつ足した合計を両方の空きに求める。
    次元か空きが分からなければ 0 とみなさず保留する。
    """
    if not chunks:
        return
    if with_vectors and (type(dim) is not int or dim <= 0):
        raise Halt(HELD, "embedding_dim_unknown")
    from .. import disk_estimate, es_publish
    from . import checkpoints, indices

    body = sum(len(chunk.id.encode("utf-8")) + len(json.dumps(chunk.body, ensure_ascii=False).encode("utf-8"))
               for chunk in chunks)
    needs = disk_estimate.append_needs(world, body, len(chunks), dim if with_vectors else 0)
    need = es_publish.space_need(0, needs["es"], other_bytes=needs["embed"])
    free = [indices._es_free_bytes(), *([checkpoints._cache_free_bytes(world)] if with_vectors else [])]
    if any(value is None for value in free):
        raise Halt(HELD, "space_unknown")
    if min(free) < need:
        raise Halt(HELD, "insufficient_space")


def _check_name(world: str, rel: str) -> None:
    from .. import path_rules
    from ..ingest import text_kind

    if not isinstance(rel, str) or "\x00" in rel or any(part in ("", ".", "..") for part in rel.split("/")):
        raise Halt(FAILED, "invalid_path")
    if text_kind.is_sensitive_doc_id(rel):
        raise Halt(STALE, "sensitive")
    try:
        excluded = path_rules.rules_for(world).excluded(rel)
    except path_rules.PathRulesUnavailable:
        raise Halt(HELD, "path_rules_unavailable") from None
    if excluded:
        raise Halt(STALE, "path_excluded")


def _live_record(world: str) -> dict:
    """呼び出し元が選んだ公開版が、DB の今の公開版と同じかを確かめる。"""
    from ..publication import binding, state

    record = binding.current(world)
    if not record or record.get("status") != "ready" or not record.get("sig") or not record.get("access"):
        raise Halt(HELD, "publication_not_bound")
    latest = state.read(world)
    if not latest or latest.get("busy"):
        raise Halt(HELD, "publication_busy")
    if latest["live"]["id"] != record["id"]:
        raise Halt(STALE, "publication_changed")
    return record


def _generation(world: str) -> str:
    from .. import worlds
    from ..ingest import derived_generation

    generation = derived_generation.active_generation_id(worlds.derived_dir(world))
    if not generation:
        raise Halt(HELD, "generation_unavailable")
    return str(generation)


def _published_document(world: str, rel: str) -> dict:
    from ..store import ocr_documents

    document = ocr_documents.publication_state(world, rel)
    if document is None or not document["published_hash"] or document["published_seq"] != document["change_seq"]:
        raise Halt(HELD, "ocr_not_published")
    return document


def _check_evidence(world: str, rel: str, source_hash: str) -> None:
    from ..ingest import ocr_text_sync

    current = ocr_text_sync.current_content_hash(world, rel)
    if not source_hash or bare_hash(current) != source_hash:
        raise Halt(STALE, "source_changed")


def _check_source(world: str, rel: str, record: dict, source_hash: str, known_stat: tuple | None) -> tuple:
    """公開時の明細・OCR が読んだ中身と、今の原本が同じかを確かめる。返値は原本の `stat` の控え。"""
    from .. import worlds
    from ..publication import manifest, state

    root = worlds.world_dir(world)
    if not root:
        raise Halt(HELD, "source_unavailable")
    root = Path(root)
    try:
        if manifest.reading_conditions(world, root) != record["access"]:
            raise Halt(HELD, "source_conditions_changed")
        source_stat, digest = _read_source(root, rel, known_stat)
    except (FileNotFoundError, NotADirectoryError):
        raise Halt(STALE, "source_missing") from None
    except OSError:
        raise Halt(HELD, "source_unreadable") from None
    if known_stat is not None:
        if source_stat != known_stat:
            raise Halt(STALE, "source_changed")
        return source_stat
    # 資料フォルダ全体は歩かない（文書ごとに呼ばれるため）。全体の照合は検索の側が行う
    published = (state.files(world, record) or {}).get(rel)
    if not published:
        raise Halt(HELD, "source_not_in_publication")
    published_hash = published[3] if len(published) > 3 else None
    same = published_hash == digest if published_hash else list(published[:3]) == list(source_stat[:3])
    if digest != source_hash or not same:
        raise Halt(STALE, "source_changed")
    return source_stat


def _read_source(root: Path, rel: str, known_stat: tuple | None) -> tuple:
    from .. import safe_open

    fd = safe_open.open_file_nofollow_walk(root, PurePosixPath(rel).parts)
    with os.fdopen(fd, "rb") as stream:
        before = _stat_of(stream)
        if known_stat is not None:
            return before, None
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stat_of(stream) != before:
            raise Halt(STALE, "source_changed")
    return before, digest


def _stat_of(stream) -> tuple:
    st = os.fstat(stream.fileno())
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_dev, st.st_ino
