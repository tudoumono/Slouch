"""OCR の後追いで増える容量の見積もりと、書き込み前の空きの判定。"""
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate, es_publish
from sherpa.es import (base, checkpoints, embed_cache, indices, ocr_index, ocr_index_chunks, ocr_index_guard,
                       ocr_index_store, ocr_index_vectors)
from sherpa.ingest import initial_space

DIM = 1024


def _ooxml(images):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
        for i in range(images):
            zf.writestr(f"word/media/image{i}.png", f"image-{i}")
    return buf.getvalue()


def _identity(path):
    st = path.stat()
    return [st.st_mtime_ns, st.st_ctime_ns, st.st_size]


def _set_ocr(monkeypatch, enabled):
    monkeypatch.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda *a, **k: enabled)


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """まだ無い i8 のキャッシュ。"""
    monkeypatch.setattr(embed_cache, "_embed_cache_db_path", lambda world: tmp_path / "missing.sqlite")
    monkeypatch.setattr(embed_cache, "_embed_cache_kind", lambda path: "i8")


def _chunk(i=0, text="読み取った文字"):
    return ocr_index_chunks.Chunk(f"ocrchunk:{i}", text, {"text": text})


def _set_free(monkeypatch, es, cache_free):
    monkeypatch.setattr(indices, "_es_free_bytes", lambda *a, **k: es)
    monkeypatch.setattr(checkpoints, "_cache_free_bytes", lambda *a, **k: cache_free)


def _need(chunks, dim):
    body = sum(len(c.id.encode()) + len(json.dumps(c.body, ensure_ascii=False).encode()) for c in chunks)
    needs = disk_estimate.append_needs("w", body, len(chunks), dim)
    return es_publish.space_need(0, needs["es"], other_bytes=needs["embed"])


# ---- 初回の見積もり ----

@pytest.mark.parametrize(("family", "media", "images"), [("image", None, 1), ("docx", 3, 3)])
def test_initial_needs_include_ocr_additions(monkeypatch, family, media, images):
    counts = disk_estimate._new_counts()
    disk_estimate._add(counts, family, 1000, media=media)
    _set_ocr(monkeypatch, False)
    off = disk_estimate.compute_needs(counts, None, mode="register", dim=DIM)
    _set_ocr(monkeypatch, True)
    on = disk_estimate.compute_needs(counts, None, mode="register", dim=DIM)

    chunks = images * disk_estimate._OCR_IMAGE_CHUNKS
    per_chunk = disk_estimate._OCR_CHUNK_ES_BYTES + disk_estimate._ES_VECTOR_BYTES_PER_DIM * DIM
    assert off["ocr"] == 0
    assert on["ocr"] == images * disk_estimate._OCR_IMAGE_BYTES
    assert on["es"] - off["es"] == pytest.approx(chunks * per_chunk * es_publish.ES_PEAK_FACTOR, abs=2)
    assert on["embed"] - off["embed"] == pytest.approx(chunks * disk_estimate._cache_row_bytes(DIM), abs=2)


def test_unknown_images_are_not_counted_as_zero(monkeypatch):
    counts = disk_estimate._new_counts()
    disk_estimate._add(counts, "docx", 1000, media=0)
    disk_estimate._add(counts, "docx", 1000)
    disk_estimate._add(counts, "legacy", 1000)
    disk_estimate._add(counts, "archive", 1000)
    disk_estimate._add(counts, "text", 1000)
    _set_ocr(monkeypatch, True)
    assert disk_estimate.ocr_unknown_files(counts) == 3
    _set_ocr(monkeypatch, False)
    assert disk_estimate.ocr_unknown_files(counts) == 0


@pytest.mark.parametrize("enabled", [True, False])
def test_preview_reports_unknown_count_only_in_related_lines(monkeypatch, tmp_path, enabled):
    _set_ocr(monkeypatch, enabled)
    monkeypatch.setattr(disk_estimate, "initial_cache_linked", lambda: True)
    monkeypatch.setattr(disk_estimate.log_setup, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(disk_estimate.log_files, "read_policy", lambda path: {"log_max_mb": 50})
    counts = disk_estimate._new_counts()
    for family, media in (("docx", None), ("legacy", None), ("archive", None), ("docx", 2), ("image", None)):
        disk_estimate._add(counts, family, 1000, media=media)
    fss = {place: disk_estimate.Fs(("dev", i), 10**15, 10**15) for i, place in enumerate(disk_estimate.PLACES)}

    result = disk_estimate._estimate(counts, disk_estimate._new_counts(), None, "register", fss, without_vectors=True)

    assert "ocr_unknown_files" not in result
    texts = {place: line["text"] for line in result["lines"] for place in line["places"]}
    assert {"derived", "es", "neo4j"} <= set(texts)
    assert ("ocr" in texts) is enabled
    note = "。3件の資料は画像の数が分からず、文字読み取りで増える分を含んでいません"
    assert {place for place, text in texts.items() if note in text} == ({"es", "ocr"} if enabled else set())
    assert enabled or not any("画像の数が分からず" in text for text in texts.values())


def test_count_ooxml_media_distinguishes_none_from_zero():
    assert disk_estimate.count_ooxml_media(io.BytesIO(_ooxml(2))) == 2
    assert disk_estimate.count_ooxml_media(io.BytesIO(_ooxml(0))) == 0
    assert disk_estimate.count_ooxml_media(io.BytesIO(b"broken")) is None


def test_registration_media_requires_matching_identity(monkeypatch, tmp_path):
    _set_ocr(monkeypatch, True)
    for name in ("a.docx", "changed.docx"):
        (tmp_path / name).write_bytes(_ooxml(2))
    manifest = {"a.docx": _identity(tmp_path / "a.docx"), "changed.docx": [0, 0, 1], "old.doc": [0, 0, 1]}

    measured = initial_space._with_media({}, manifest, tmp_path)

    assert measured == {}
    assert measured.media == {"a.docx": 2}


def test_expanded_counts_keep_registration_media(monkeypatch, tmp_path):
    _set_ocr(monkeypatch, True)
    inner = tmp_path / "inner.docx"
    inner.write_bytes(_ooxml(3))
    monkeypatch.setattr(initial_space, "_expanded_files", lambda root: iter([("inner.docx", inner.stat())]))
    measured = disk_estimate.MeasuredSources({}, {"a.docx": 2})

    counts = initial_space._expanded_counts({"a.docx": [0, 0, 10], "b.zip": [0, 0, 10]}, tmp_path, measured)

    assert counts["ocr_media"] == 5
    assert disk_estimate.ocr_unknown_files(counts) == 0


# ---- 後追いの判定 ----

def test_append_needs_use_actual_dim_and_cache_format(monkeypatch, cache):
    needs = disk_estimate.append_needs("w", 1000, 2, DIM)
    vectors = 2 * DIM * disk_estimate._ES_VECTOR_BYTES_PER_DIM
    assert needs["es"] == pytest.approx((1000 + vectors) * es_publish.ES_PEAK_FACTOR, abs=1)
    assert needs["embed"] == 2 * 2 * disk_estimate._cache_row_bytes(DIM, embed_cache.I8_PAGE_SIZE)
    assert disk_estimate.append_needs("w", 1000, 2, 0)["embed"] == 0

    sizes = []
    for kind in ("f32", "json"):
        monkeypatch.setattr(embed_cache, "_embed_cache_kind", lambda path, kind=kind: kind)
        sizes.append(disk_estimate.append_needs("w", 1000, 2, DIM)["embed"])
    assert needs["embed"] < sizes[0] < sizes[1]

    def unreadable(path):
        raise OSError

    monkeypatch.setattr(embed_cache, "_embed_cache_kind", unreadable)
    assert disk_estimate.append_needs("w", 1000, 2, DIM)["embed"] == sizes[1]


def test_space_boundary_counts_shared_disk_once(monkeypatch, cache):
    chunks = [_chunk(0), _chunk(1)]
    need = _need(chunks, DIM)
    _set_free(monkeypatch, need, need)
    ocr_index_guard.require_space("w", chunks, DIM, with_vectors=True)

    for es, cache_free in ((need - 1, need), (need, need - 1)):
        _set_free(monkeypatch, es, cache_free)
        with pytest.raises(ocr_index_guard.Halt) as stopped:
            ocr_index_guard.require_space("w", chunks, DIM, with_vectors=True)
        assert (stopped.value.state, stopped.value.reason) == ("held", "insufficient_space")


@pytest.mark.parametrize(("es", "cache_free"), [(None, 10**15), (10**15, None)])
def test_unknown_free_space_is_held(monkeypatch, cache, es, cache_free):
    _set_free(monkeypatch, es, cache_free)
    with pytest.raises(ocr_index_guard.Halt) as stopped:
        ocr_index_guard.require_space("w", [_chunk()], DIM, with_vectors=True)
    assert (stopped.value.state, stopped.value.reason) == ("held", "space_unknown")


@pytest.mark.parametrize("dim", [None, 0, True, "1024"])
def test_unknown_dim_is_held(monkeypatch, cache, dim):
    _set_free(monkeypatch, 10**15, 10**15)
    with pytest.raises(ocr_index_guard.Halt) as stopped:
        ocr_index_guard.require_space("w", [_chunk()], dim, with_vectors=True)
    assert (stopped.value.state, stopped.value.reason) == ("held", "embedding_dim_unknown")


def test_index_without_vectors_ignores_cache_disk(monkeypatch):
    _set_free(monkeypatch, 10**15, None)
    ocr_index_guard.require_space("w", [_chunk()], None, with_vectors=False)


def test_nothing_to_add_needs_no_space(monkeypatch):
    _set_free(monkeypatch, None, None)
    ocr_index_guard.require_space("w", [], None, with_vectors=True)


@pytest.mark.parametrize(("dim", "free", "reason"), [(DIM, 0, "insufficient_space"), (None, 10**15, "embedding_dim_unknown")])
def test_sync_is_held_before_touching_index(monkeypatch, cache, dim, free, reason):
    touched = []
    ec = {"provider": "p", "url": "u", "model": "m", "dim": dim}
    snapshot = SimpleNamespace(content_sig="sig", published_hash="hash")
    monkeypatch.setattr(ocr_index_guard, "check", lambda *a, **k: snapshot)
    monkeypatch.setattr(base, "available", lambda *a, **k: True)
    monkeypatch.setattr(ocr_index_store, "locate", lambda *a: ocr_index_store.Target("index", {}, 0, True))
    monkeypatch.setattr(ocr_index_store, "body_texts", lambda *a: [])
    monkeypatch.setattr(ocr_index_store, "existing",
                        lambda *a, **k: ocr_index_store.Existing(frozenset(), frozenset()))
    monkeypatch.setattr(ocr_index_store, "apply", lambda *a, **k: touched.append("apply"))
    monkeypatch.setattr(ocr_index_chunks, "build_ocr_chunks",
                        lambda world, rel, *, body_texts, published_hash, content_sig: [_chunk()])
    monkeypatch.setattr(ocr_index_vectors, "destination", lambda meta: ec)

    def embed(world, texts, ec, *, job, recheck):
        recheck()
        touched.append("embed")
        return [[0.0]] * len(texts)

    monkeypatch.setattr(ocr_index_vectors, "embed", embed)
    _set_free(monkeypatch, free, free)

    result = ocr_index.sync_document("w", "a.png", job="ocr:1")

    assert (result["state"], result["reason"]) == ("held", reason)
    assert touched == []
