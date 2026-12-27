"""索引の入れ替えで消える OCR の断片の引き継ぎ（`sherpa.es.ocr_carry`）。ES・PostgreSQL には接続しない。"""
from __future__ import annotations

import errno
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from sherpa.es import build, doc_replace, embed_cache, ocr_carry, partial
from sherpa.ingest import derived_generation, ocr_text_sync
from sherpa.publication import binding
from sherpa.store import db

WORLD = "w"
EC = {"provider": "p", "model": "m", "dim": 4}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """本物の SQLite のキャッシュと、`{rel: [OCR の本文]}` を返す偽の索引。"""
    index: dict = {}
    queries: list = []

    def scroll(idx, query, source, on_page):
        queries.append(query)
        filters = query["bool"]["filter"]
        assert {"term": {"extraction_method": "ocr_text"}} in filters
        rels = next((f["terms"]["doc_id"] for f in filters if "terms" in f), None)
        hits = [{"_id": f"{rel}:{text}", "_source": {"doc_id": rel, "text": text}}
                for rel, texts in index.items() if rels is None or rel in rels for text in texts]
        return on_page(hits) if hits else False

    monkeypatch.setattr(embed_cache.worlds, "semantic_dir", lambda world: tmp_path)
    monkeypatch.setattr(embed_cache, "_chunk_key", lambda ec, text: "k:" + text)
    monkeypatch.setattr(doc_replace, "_scroll_each", scroll)
    monkeypatch.setattr(ocr_carry, "_wanted", lambda world, rel: not rel.startswith("gone"))
    return SimpleNamespace(index=index, queries=queries)


def _put(*keys):
    conn = embed_cache._embed_cache_connect(WORLD, create=True)
    with conn:
        conn.executemany(f"INSERT OR REPLACE INTO {conn.table}(key, vec) VALUES (?, ?)", [(k, b"\x01\x02\x03\x04") for k in keys])
    conn.close()


def _keys(table=None):
    conn = embed_cache._embed_cache_connect(WORLD, create=False)
    if conn is None:
        return set()
    try:
        return {row[0] for row in conn.execute(f"SELECT key FROM {table or conn.table}")}
    finally:
        conn.close()


def _rebuild(*body):
    embed_cache._live_keys_reset(WORLD)
    embed_cache._live_keys_add(WORLD, body)
    assert ocr_carry.save_keys(WORLD, "idx", EC) is not None
    embed_cache._prune_embed_cache(WORLD)


def test_full_rebuild_keeps_existing_ocr_vectors_even_before_reflection(cache):
    _put("k:body", "k:ocr", "k:old")
    cache.index["a.pdf"] = ["ocr"]
    _rebuild("k:body")
    assert _keys() == {"k:body", "k:ocr"}
    cache.index.clear()          # 入れ直しが済む前の 2 回目
    _rebuild("k:body")
    assert _keys() == {"k:body", "k:ocr"}
    assert len(cache.queries) == 2


def test_ocr_only_world_keeps_cache(cache):
    _put("k:ocr")
    cache.index["scan.png"] = ["ocr"]
    _rebuild()
    assert _keys() == {"k:ocr"}


def test_replaced_and_removed_ocr_keys_are_released(cache):
    _put("k:body", "k:v1", "k:v2", "k:x")
    cache.index.update({"a.pdf": ["v1"], "gone.pdf": ["x"]})
    _rebuild("k:body")
    assert _keys() == {"k:body", "k:v1"}
    _put("k:v2")
    cache.index["a.pdf"] = ["v2"]
    _rebuild("k:body")
    assert _keys() == {"k:body", "k:v2"}


def test_prune_without_ocr_is_unchanged(cache):
    _put("k:body", "k:old")
    embed_cache._prune_embed_cache(WORLD, ["k:body"])
    assert _keys() == {"k:body"}
    embed_cache._prune_embed_cache(WORLD, [])
    assert not embed_cache._embed_cache_db_path(WORLD).exists()


@pytest.mark.parametrize("readable", [True, False])
def test_settle_prunes_only_when_ocr_was_read(cache, monkeypatch, readable):
    _put("k:body", "k:ocr", "k:old")
    cache.index["a.pdf"] = ["ocr"]
    embed_cache._live_keys_reset(WORLD)
    embed_cache._live_keys_add(WORLD, ["k:body"])
    monkeypatch.setattr(build.substage, "begin", lambda *a, **k: None)
    monkeypatch.setattr(build.indices, "_index_meta_read", lambda world: ({}, False))
    monkeypatch.setattr(build.es_publish, "embed_feature_matches", lambda ec, meta: True)
    if not readable:
        def broken(*args):
            raise ValueError("incomplete_search")
        monkeypatch.setattr(doc_replace, "_scroll_each", broken)
    assert build._settle_embed_cache(WORLD, EC, False) is True
    assert _keys() == {"k:body", "k:ocr"} | (set() if readable else {"k:old"})


def test_partial_reads_only_replaced_docs_and_spares_their_keys(cache):
    _put("k:a", "k:gone", "k:other", "k:body")
    cache.index.update({"a.pdf": ["a"], "gone.pdf": ["gone"], "other.pdf": ["other"]})
    plan = doc_replace._Plan(docs=[doc_replace._DocPlan(rel, Path(rel)) for rel in ("a.pdf", "gone.pdf")])
    assert doc_replace._keep_ocr_keys(WORLD, "src", EC, plan)
    assert plan.keys == {"k:a"}
    assert _keys("ocr_keys") == {"k:a"}
    assert [q["bool"]["filter"][1] for q in cache.queries] == [{"terms": {"doc_id": ["a.pdf"]}}]
    assert embed_cache._embed_cache_delete_keys(WORLD, ["k:a", "k:gone", "k:body"]) == 2
    assert _keys() == {"k:a", "k:other"}


def test_cache_failure_does_not_fail_the_replacement(cache, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("locked")
    monkeypatch.setattr(ocr_carry, "save_keys", broken)
    assert doc_replace._keep_ocr_keys(WORLD, "src", EC, doc_replace._Plan()) is False


@pytest.fixture
def executed(monkeypatch):
    calls: list = []
    connection = type("Connection", (), {"execute": lambda self, sql, params: calls.append((sql, params))})()
    monkeypatch.setattr(db, "_ensure", lambda: None)
    monkeypatch.setattr(db, "_connect", lambda: nullcontext(connection))
    return calls


@pytest.mark.parametrize("record, generation", [({"id": "g1"}, "g1"), (None, None)])
def test_mark_lost_resets_done_rows_of_the_bound_generation(executed, monkeypatch, record, generation):
    monkeypatch.setattr(binding, "current", lambda *args: record)
    ocr_carry.mark_lost(WORLD)
    ocr_carry.mark_lost(WORLD, ["a.pdf", "gone.pdf"])
    ocr_carry.mark_lost(WORLD, [])
    assert [params for _sql, params in executed] == [
        {"world": WORLD, "generation": generation, "rels": None},
        {"world": WORLD, "generation": generation, "rels": ["a.pdf", "gone.pdf"]}]   # 原本の無い文書も、断片が消えるので戻す
    assert all("public.ocr_followups" in sql and "status='done'" in sql for sql, _params in executed)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "here.pdf").write_bytes(b"x")
    monkeypatch.setattr(ocr_carry.worlds, "world_dir", lambda world: root)
    monkeypatch.setattr(ocr_carry.ocr_index_guard, "_check_name", lambda world, rel: None)
    return root


@pytest.mark.parametrize("rel, present", [("here.pdf", True), ("none.pdf", False), ("here.pdf/below.pdf", False)])
def test_presence_of_a_reachable_folder_is_certain(folder, rel, present):
    assert ocr_carry._presence(WORLD, rel) is present
    assert ocr_carry._wanted(WORLD, rel) is present
    assert not ocr_carry.unconfirmed(WORLD, [rel])


@pytest.mark.parametrize("root", [None, "missing"])
def test_unreachable_folder_is_not_taken_as_deleted(folder, monkeypatch, root):
    monkeypatch.setattr(ocr_carry.worlds, "world_dir", lambda world: root and folder / root)
    assert ocr_carry._wanted(WORLD, "here.pdf")
    assert ocr_carry.unconfirmed(WORLD, ["here.pdf"])


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOTCONN, errno.EIO])
def test_read_errors_are_not_taken_as_deleted(folder, monkeypatch, code):
    real = os.lstat

    def lstat(path, *args, **kwargs):
        if str(path).endswith("here.pdf"):
            raise OSError(code, "unseen")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(ocr_carry.os, "lstat", lstat)
    assert ocr_carry._wanted(WORLD, "here.pdf")
    assert ocr_carry.unconfirmed(WORLD, ["none.pdf", "here.pdf"])


@pytest.mark.parametrize("state, present", [("STALE", False), ("FAILED", False), ("HELD", None)])
def test_excluded_names_are_unwanted_even_if_the_original_exists(folder, monkeypatch, state, present):
    guard = ocr_carry.ocr_index_guard

    def halt(world, rel):
        raise guard.Halt(getattr(guard, state), "name")

    monkeypatch.setattr(guard, "_check_name", halt)
    assert ocr_carry._presence(WORLD, "here.pdf") is present


def test_missing_evidence_is_told_from_unreadable_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_carry.worlds, "derived_dir", lambda world: tmp_path)
    monkeypatch.setattr(derived_generation, "active_ir_dir", lambda derived: tmp_path / "ir")
    assert ocr_carry._evidence_exists(WORLD, "sub/scan.png") is False
    (tmp_path / "ir" / "sub").mkdir(parents=True)
    (tmp_path / "ir" / "sub" / "scan.png.evidence.json").write_text("broken")
    assert ocr_carry._evidence_exists(WORLD, "sub/scan.png") is True

    def lstat(path, *args, **kwargs):
        raise OSError(errno.EACCES, "unseen")

    with monkeypatch.context() as patch:
        patch.setattr(ocr_carry.os, "lstat", lstat)
        with pytest.raises(OSError):
            ocr_carry._evidence_exists(WORLD, "sub/scan.png")


def test_chunk_without_a_publication_is_never_confirmed(monkeypatch):
    monkeypatch.setattr(ocr_text_sync, "current_content_hash", lambda world, rel: "sha256:s")
    monkeypatch.setattr(ocr_carry, "_recorded_sources", lambda world, rels: {("scan.png", ""): {"s"}})
    monkeypatch.setattr(ocr_carry, "_published_from", lambda *args: True)
    assert ocr_carry._outdated(WORLD, {"scan.png": {""}}, {"scan.png"}) == {"scan.png"}
    assert ocr_carry._outdated(WORLD, {"scan.png": {"p"}}, {"scan.png"}) == set()


def _swap_full(row):
    return build._swap(WORLD, row, "new", {}, {"indexed": 0, "chunks": 0}, {}, build._EmbedRun(None), 0)


def _swap_partial(row):
    dec = partial._Decision(src="old")
    return partial._publish_partial(WORLD, "new", dec, doc_replace._Plan(), row)


@pytest.mark.parametrize("swap", [_swap_full, _swap_partial])
def test_rows_are_marked_before_the_swap_and_failure_keeps_the_old_index(monkeypatch, swap):
    steps: list = []

    def refuse(*args, **kwargs):
        steps.append("mark")
        raise RuntimeError("db")

    monkeypatch.setattr(build.substage, "begin", lambda *a, **k: None)
    monkeypatch.setattr(build.substage, "end", lambda: None)
    monkeypatch.setattr(ocr_carry, "mark_lost", refuse)
    monkeypatch.setattr(build, "_activate_index", lambda *a, **k: steps.append("swap"))
    monkeypatch.setattr(doc_replace.es_publish, "activate_index", lambda *a, **k: steps.append("swap"))
    monkeypatch.setattr(build, "_discard_building", lambda world: steps.append("discard"))
    monkeypatch.setattr(doc_replace.es_publish, "discard_building", lambda world: steps.append("discard"))
    try:
        with pytest.raises(RuntimeError):
            swap(None)
    finally:
        build.indices._building.pop(WORLD, None)
    assert steps == ["mark", "discard"]
