"""テキスト系の原本で、実際の断片化（埋め込むか・全文索引だけか・入れないか）と容量の見積もりが食い違わないこと。

実害の再現: 通常の埋め込みを通る .txt／.md／.markdown のベクトル分が見積もりから抜け、空きが足りると誤って判定する。
"""
from __future__ import annotations

import math

import pytest

from sherpa import corpus_docs, disk_estimate
from sherpa.es import doc_chunks, initial_volume

DIM = 1536


def _chunk_modes(root, rel, monkeypatch) -> set[bool]:
    """実際の断片化が返す `no_embed` の集合（ES に入れない文書は空）。"""
    doctype, branch = corpus_docs.classify_by_name(rel)
    # 資料フォルダの解決は DB を引くため、本文の読み取りだけを合成ファイルに向ける。
    monkeypatch.setattr(doc_chunks.doc_text, "read_world_doc_text",
                        lambda _world, d: (root / d["name"]).read_text(encoding="utf-8"))
    chunks, degraded = doc_chunks._iter_doc_chunk_records(
        "w", {"name": rel, "doctype": doctype, "branch": branch, "state": "ready"}, None, frozenset())
    assert degraded is None
    return {no_embed for *_, no_embed in chunks or ()}


@pytest.mark.parametrize("rel,modes", [
    ("a.txt", {False}),
    ("a.md", {False}),
    ("a.markdown", {False}),
    ("a.csv", {True}),
    ("a.cbl", set()),
])
def test_text_space_matches_actual_chunking(tmp_path, monkeypatch, rel, modes):
    monkeypatch.setenv("SHERPA_OCR_ENABLED", "0")
    (tmp_path / rel).write_text("受注,請求の確認\n" * 100, encoding="utf-8")
    assert _chunk_modes(tmp_path, rel, monkeypatch) == modes

    total, _ = disk_estimate.count_sources(tmp_path)
    deferred, embedded = (disk_estimate.compute_needs(total, None, mode="register", dim=d) for d in (0, DIM))

    assert (deferred["es"] > 0) is bool(modes)      # 本文の索引は、埋め込みを延期しても要る
    assert deferred["embed"] == 0
    has_vectors = False in modes
    assert (embedded["es"] > deferred["es"]) is has_vectors
    assert (embedded["embed"] > 0) is has_vectors


@pytest.mark.parametrize("dim", [0, DIM])
@pytest.mark.parametrize("line_bytes", [10, 100])
@pytest.mark.parametrize("rel", ["a.txt", "a.md", "a.markdown"])
def test_adjust_covers_actual_chunks_of_short_lines(tmp_path, monkeypatch, rel, line_bytes, dim):
    """断片は行数で切るため、行が短いほど原本の大きさからの見積もりは実際の断片数に足りなくなる。"""
    monkeypatch.setenv("SHERPA_OCR_ENABLED", "0")
    path = tmp_path / rel
    path.write_bytes((b"x" * (line_bytes - 1) + b"\n") * 40_000)
    monkeypatch.setattr(doc_chunks.doc_text, "read_world_doc_text",
                        lambda _world, d: (tmp_path / d["name"]).read_text(encoding="utf-8"))
    doctype, branch = corpus_docs.classify_by_name(rel)
    doc = {"name": rel, "doctype": doctype, "branch": branch, "state": "ready"}
    records, degraded = doc_chunks._iter_doc_chunk_records("w", doc, None, frozenset())
    chunks = [(len(text.encode("utf-8")), no_embed) for _, _, text, no_embed in records]
    assert degraded is None
    assert len(chunks) == 1000 and not any(no_embed for _, no_embed in chunks)

    manifest = {rel: (0, 0, path.stat().st_size)}
    needs = disk_estimate.manifest_needs(manifest, dim)
    out = initial_volume.adjust("w", [doc], None, frozenset(), manifest, dim, needs)

    floor = disk_estimate.COEFS["document"].es_chunk_bytes
    body = sum(max(floor, size) for size, _ in chunks)
    vectors = len(chunks) * dim * disk_estimate._ES_VECTOR_BYTES_PER_DIM
    assert out["es"] >= math.ceil((body + vectors) * disk_estimate._ES_PEAK_FACTOR)
    if dim:
        assert out["embed"] >= len(chunks) * disk_estimate._cache_row_bytes(dim)
    else:
        assert out["embed"] == 0
