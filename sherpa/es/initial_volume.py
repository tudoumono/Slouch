"""初回の OOXML・旧形式の表（.xls）・文書テキスト（.txt／.md／.markdown）の変換後に、索引と埋め込みの追加容量を見直す。
保存済みの埋め込みがある再開では、ほかの変換結果も読み、保存済みの分を追加容量から除く。"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .. import disk_estimate
from ..ingest import background
from . import base, doc_chunks, saved_vectors

# .xls は事前に中身を数えられず係数だけで見積もるため、行数の多い表の不足は変換後にしか分からない。
# 文書テキストも大きさだけで見積もるため、短い行が多いと断片数が不足する。
_FAMILIES = {**disk_estimate._OOXML, ".xls": "legacy", **dict.fromkeys(disk_estimate._DOCUMENT_EXT, "document")}
# 係数で足りる種類は、保存済みの埋め込みを差し引くときだけ読む。
_SAVED_FAMILIES = {**_FAMILIES, ".pdf": "pdf", ".doc": "legacy", ".ppt": "legacy",
                   **dict.fromkeys((".png", ".jpg", ".jpeg"), "image")}
TARGET_EXTS = tuple(_SAVED_FAMILIES)


@dataclass
class Volume:
    """最後まで読めた文書の、本文の量とベクトルの数（種類別）。"""
    items: dict = field(default_factory=dict)
    sizes: Counter = field(default_factory=Counter)
    vectors: Counter = field(default_factory=Counter)

    def add(self, rel, identity, family, stats):
        self.items.setdefault(family, {})[rel] = identity
        self.sizes[family] += stats[0]
        self.vectors[family] += stats[1]


def count_records(records, family, stats, on_input=None):
    """`stats`（本文の量・ベクトルの数）へ足しながら読む。途中で読めなくなっても、そこまでの数が呼び出し元に残る。"""
    floor = disk_estimate.COEFS[family].es_chunk_bytes
    for i, (_, body, text, skip) in enumerate(records):
        if i % 256 == 0:
            background.raise_if_stop_requested()
        stats[0] += max(floor, len(body.get("text", "").encode("utf-8")))
        if not skip:
            stats[1] += 1
            if on_input is not None:
                on_input(text)


def _text_needs(items, dim, measured, max_rows):
    """文字読み取りで後から増える分を除いた見積もり。実測した本文の量で、その分を打ち消さない。"""
    needs = disk_estimate.manifest_needs(items, dim, measured=measured, max_rows=max_rows)
    if not disk_estimate.ocr_routes.ocr_enabled():
        return needs
    counts = disk_estimate._new_counts()
    source_ext, text_ext = disk_estimate._family_sets()
    media = getattr(measured, "media", {})
    for name, values in items.items():
        disk_estimate._add(counts, disk_estimate.family_of(name, source_ext, text_ext), values[2], media=media.get(name))
    later = disk_estimate._ocr_additions(counts, dim)
    return {**needs, "es": needs["es"] - math.ceil(later["es"] * disk_estimate._ES_PEAK_FACTOR),
            "embed": needs["embed"] - math.ceil(later["embed"])}


def raise_to_measured(needs, volume, dim, *, measured=None, max_rows=None):
    """実測が見積もりより大きい種類だけ増やす。別形式の余裕で不足を相殺しない。"""
    result = dict(needs)
    for family, items in volume.items.items():
        estimated = _text_needs(items, dim, measured, max_rows)
        size, vectors = volume.sizes[family], volume.vectors[family]
        vector_bytes = vectors * dim * disk_estimate._ES_VECTOR_BYTES_PER_DIM
        es = math.ceil((size + vector_bytes) * disk_estimate._ES_PEAK_FACTOR)
        cache = vectors * disk_estimate._cache_row_bytes(dim) if dim else 0
        for key, actual in (("es", es), ("embed", cache)):
            result[key] += max(0, actual - estimated[key])
    return result


def without_saved(world, needs, dim, counter, partial=0):
    """本文と一致した保存済みの埋め込みを、これからキャッシュへ書く量から除く。
    守ること: `raise_to_measured` の後に呼ぶ（読んだ文書の全ベクトルが `needs` に入っていないと、引き過ぎる）。
    `partial` は、途中で読めなくなり `needs` に実測を入れていない文書のベクトルの数。
    """
    hits = counter.hits(dim) if counter is not None and dim else None
    if hits is None or counter.saved is None or not needs.get("embed"):
        return needs
    row = disk_estimate._cache_row_bytes(dim)
    left = max(0, needs["embed"] - max(0, hits - partial) * row)
    copies = counter.saved.rows * saved_vectors.KEY_COPY_BYTES
    if counter.saved.kind != "i8":
        # 旧形式のキャッシュが残っていれば、i8 を作らずにその形式で追記する。
        left = math.ceil(left * disk_estimate._append_row_bytes(world, dim) / row)
        return disk_estimate.CacheFittedNeeds({**needs, "embed": left + copies})
    return {**needs, "embed": left + copies}


def _measure(world, doc, derived, rag_exts, family, stats, on_input):
    records, _ = doc_chunks._iter_doc_chunk_records(world, doc, derived, rag_exts)
    if records is None:
        return False
    count_records(records, family, stats, on_input)
    return True


def _read_documents(world, docs, derived, rag_exts, manifest, counter):
    families = _FAMILIES if counter is None else _SAVED_FAMILIES
    on_input = None if counter is None else counter.add
    volume, partial = Volume(), 0
    for doc in docs:
        rel = doc["name"]
        ext = Path(rel).suffix.lower()
        family = families.get(ext)
        if family is None or rel not in manifest or rel in volume.items.get(family, ()):
            continue
        if doc.get("state") == "unreadable":
            continue
        background.raise_if_stop_requested()
        stats = [0, 0]
        try:
            if not _measure(world, doc, derived, rag_exts, family, stats, on_input):
                continue
        except background.StopRequested:
            raise
        except (OSError, ValueError, KeyError, EOFError) as exc:
            base._log.warning("初回の変換後に容量を確認できません: %s", type(exc).__name__)
            if ext not in _FAMILIES:   # 差し引きのためだけに読んだ文書は、元の見積もりを残す
                partial += stats[1]
                continue
            raise background.LowDiskStop(None) from None
        volume.add(rel, manifest[rel], family, stats)

    missing = sum(name.lower().endswith(tuple(families)) for name in manifest)
    missing -= sum(map(len, volume.items.values()))
    if missing:
        base._log.warning("変換後に断片数を確認できず原本の見積もりを維持した資料=%d", missing)
    return volume, partial


def adjust(world, docs, derived, rag_exts, manifest, dim, needs):
    """実際の索引と同じ束ね方で数え、不足を足し、保存済みの埋め込みを除く。"""
    dim = dim or 0
    with saved_vectors.counting(world, dim) as counter:
        volume, partial = _read_documents(world, docs, derived, rag_exts, manifest, counter)
        return without_saved(world, raise_to_measured(needs, volume, dim), dim, counter, partial)
