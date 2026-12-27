"""`es.ocr_index.sync_document`: 差分の追記・旧版の削除・件数の印・競合と失敗での停止。"""
from __future__ import annotations

import contextlib
import json
import logging
import sys
from array import array
from types import SimpleNamespace

import pytest
from psycopg.errors import LockNotAvailable

import sherpa.ingest
from sherpa import store, worlds
from sherpa.es import (base, checkpoints, embed_fill, indices, ocr_index, ocr_index_chunks, ocr_index_guard,
                       ocr_index_store, ocr_index_vectors)
from sherpa.ingest import importance

WORLD = "w1"
REL = "scan/契約書.pdf"
JOB = "ocr:" + "a" * 64
SIG = "sig-1"
HASH = "sha256:" + "b" * 64
EC = {"provider": "ollama", "url": "http://localhost:1", "model": "m", "dim": 3}
GB = 1024 ** 3
SNAPSHOT = ocr_index_guard.Snapshot("pub-1", SIG, "gen-1", 4, "b" * 64, "c" * 64, (1, 2, 3, 4, 5))


def _matches(doc: dict, query: dict) -> bool:
    (kind, value), = query.items()
    if kind == "term":
        (field, wanted), = value.items()
        return doc.get(field) == wanted
    if kind == "exists":
        return doc.get(value["field"]) is not None
    assert kind == "bool"
    return (all(_matches(doc, q) for q in value.get("filter", []))
            and not any(_matches(doc, q) for q in value.get("must_not", [])))


class FakeES:
    """使う要求だけに答える ES。断片と `_meta` を持ち、書き込みの要求を控える。"""

    def __init__(self):
        self.name = base._index(WORLD) + "-g1"
        self.docs = {
            "body-1": {"doc_id": REL, "text": "本文の断片", "embedding": "010203"},
            "other-1": {"doc_id": "other.docx", "text": "別の文書", "embedding": "010203"},
        }
        self.meta = {"content_sig": SIG, "doc_count": 2, "ingest_no": 7, "embed_provider": "ollama", "dim": 3}
        self.writes: list = []
        self.metas: list = []
        self.bulk_reply = None
        self.fail_delete = False

    def __call__(self, method, path, body=None, ndjson=False, timeout=30):
        route = path.split("?")[0]
        if route == "/":
            return {}
        if route.startswith("/_alias/"):
            return {self.name: {"aliases": {base._index(WORLD): {}}}}
        if route == "/_search/scroll":
            return {"hits": {"hits": []}}
        index, _, action = route.strip("/").partition("/")
        assert index == self.name, "物理索引以外へ要求を送った"
        return getattr(self, action)(method, body)

    def _mapping(self, method, body):
        if method == "GET":
            return {self.name: {"mappings": {"_meta": dict(self.meta)}}}
        assert list(body) == ["_meta"], "マッピングの欄は変えない"
        self.meta = dict(body["_meta"])
        self.metas.append(self.meta)
        return {"acknowledged": True}

    def _count(self, _method, body):
        docs = self.docs.values()
        return {"count": len(docs) if body is None else sum(_matches(d, body["query"]) for d in docs)}

    def _search(self, _method, body):
        hits = [{"_id": i, "_source": d} for i, d in self.docs.items() if _matches(d, body["query"])]
        return {"_scroll_id": "s", "hits": {"hits": hits}}

    def _refresh(self, _method, _body):
        return {"_shards": {"failed": 0}}

    def _bulk(self, _method, payload):
        self.writes.append(payload)
        rows = [json.loads(line) for line in payload.splitlines()]
        if "delete" in rows[0]:
            if self.fail_delete:
                return {"errors": True, "items": []}
            for row in rows:
                self.docs.pop(row["delete"]["_id"], None)
            return {"errors": False, "items": []}
        for action, doc in zip(rows[::2], rows[1::2]):
            self.docs[action["index"]["_id"]] = doc
        return self.bulk_reply or {"errors": False, "items": []}

    def ocr(self) -> dict:
        return {i: d for i, d in self.docs.items() if d.get("extraction_method") == ocr_index_chunks.METHOD}


def _item(text: str, chunk_id: str, *, page=1, image="page-1", digest=HASH) -> dict:
    return {"text": text, "page": page, "image": image, "chunk_id": chunk_id, "publication_hash": digest}


@pytest.fixture
def env(monkeypatch, tmp_path):
    es = FakeES()
    state = SimpleNamespace(es=es, items=[_item("一頁の文字", "c1"), _item("二頁の文字", "c2", page=2, image="page-2")],
                            sent=[], body_texts=None, snapshot=SNAPSHOT, ec=dict(EC), checks=0,
                            free=100 * GB)

    def check(_world, _rel, *, known=None):
        state.checks += 1
        if known is not None and known != state.snapshot:
            raise ocr_index_guard.Halt("stale", "publication_changed")
        return state.snapshot

    def build_chunks(_world, _rel, *, body_texts=()):
        state.body_texts = list(body_texts)
        return state.items

    def embed(_world, texts, ec, _guard=None, **_kw):
        state.sent.append((list(texts), ec))
        return [array("b", [1, 2, 3])] * len(texts), 0, len(texts)

    @contextlib.contextmanager
    def world_lock(_world, *, timeout_ms=None):
        assert timeout_ms
        yield

    stub = SimpleNamespace(build_chunks=build_chunks)
    monkeypatch.setitem(sys.modules, "sherpa.ingest.ocr_chunks", stub)
    monkeypatch.setattr(sherpa.ingest, "ocr_chunks", stub, raising=False)
    monkeypatch.setattr(base, "_req", es)
    monkeypatch.setattr(ocr_index_guard, "check", check)
    monkeypatch.setattr(ocr_index_vectors, "destination", lambda _meta: state.ec)
    monkeypatch.setattr(ocr_index_vectors, "_deferred_by_admin", lambda _world: False)
    monkeypatch.setattr(embed_fill, "_embed_fill", embed)
    monkeypatch.setattr(indices, "_es_free_bytes", lambda **_kw: state.free)
    monkeypatch.setattr(checkpoints, "_cache_free_bytes", lambda _world: state.free)
    monkeypatch.setattr(worlds, "world_dir", lambda _world: tmp_path)
    monkeypatch.setattr(importance, "resolve_for_world", lambda *_a, **_kw: {})
    monkeypatch.setattr(store, "world_lock", world_lock)
    return state


def _sync():
    return ocr_index.sync_document(WORLD, REL, job=JOB)


def test_scan_is_indexed_like_a_normal_document(env):
    untouched = {i: dict(d) for i, d in env.es.docs.items()}

    result = _sync()

    assert (result["state"], result["reason"], result["indexed"]) == ("done", "", 2)
    assert result["bytes_added"] == len(env.es.writes[0].encode("utf-8"))
    pages = {d["locator"]["page"]: d for d in env.es.ocr().values()}
    assert pages[2]["text"] == "二頁の文字" and pages[2]["locator"]["image"] == "page-2"
    assert {pages[1][k] for k in ("doc_id", "ext", "branch")} == {REL, ".pdf", "office"}
    assert "scan" in pages[1]["scopes"]
    assert all(d["embedding"] and "vector_status" not in d for d in pages.values())
    assert {i: env.es.docs[i] for i in untouched} == untouched
    assert env.body_texts == ["本文の断片"]


def test_count_mark_matches_and_other_meta_is_kept(env):
    before = dict(env.es.meta)
    _sync()
    assert env.es.metas[0]["ocr_pending"] == {"body": 2}, "書く前に控えを残す"
    assert env.es.meta == {**before, "doc_count": 4}


def test_embedding_gets_recovery_job(env):
    _sync()
    (texts, ec), = env.sent
    assert texts == ["一頁の文字", "二頁の文字"]
    assert ec == {**EC, "_recovery_job": JOB}


def test_second_call_writes_and_sends_nothing(env):
    _sync()
    env.es.writes.clear()
    env.es.metas.clear()
    env.sent.clear()
    assert _sync() == {"state": "done", "reason": "", "indexed": 2, "bytes_added": 0}
    assert not env.es.writes and not env.es.metas and not env.sent


def test_new_publication_replaces_only_ocr_chunks(env):
    _sync()
    old = set(env.es.ocr())
    digest = "sha256:" + "d" * 64
    env.snapshot = ocr_index_guard.Snapshot("pub-1", SIG, "gen-1", 5, "d" * 64, "c" * 64, (1, 2, 3, 4, 5))
    env.items = [_item("直した文字", "c1", digest=digest)]

    assert _sync()["state"] == "done"

    assert [d["text"] for d in env.es.ocr().values()] == ["直した文字"]
    assert not old & set(env.es.docs)
    assert {"body-1", "other-1"} <= set(env.es.docs)
    assert env.es.meta["doc_count"] == 3


def test_empty_publication_removes_old_ocr(env):
    _sync()
    env.items = []
    assert _sync()["indexed"] == 0
    assert set(env.es.docs) == {"body-1", "other-1"} and env.es.meta["doc_count"] == 2


def test_index_without_vectors_gets_text_only(env):
    env.ec = None
    assert _sync()["state"] == "done"
    assert not env.sent
    assert all("embedding" not in d for d in env.es.ocr().values())


def test_incomplete_embedding_writes_nothing(env, monkeypatch):
    monkeypatch.setattr(embed_fill, "_embed_fill", lambda _w, texts, *_a, **_kw: ([None] * len(texts), 0, 0))
    result = _sync()
    assert (result["state"], result["reason"]) == ("held", "embedding_incomplete")
    assert not env.es.writes and not env.es.metas


@pytest.mark.parametrize("free, reason", [(None, "space_unknown"), (GB, "insufficient_space")])
def test_space_is_checked_before_sending(env, free, reason):
    env.free = free
    result = _sync()
    assert (result["state"], result["reason"]) == ("held", reason)
    assert not env.sent and not env.es.writes


def test_change_during_embedding_is_stale(env, monkeypatch):
    def embed(_world, texts, *_a, **_kw):
        env.snapshot = ocr_index_guard.Snapshot("pub-2", SIG, "gen-1", 4, "b" * 64, "c" * 64, (1, 2, 3, 4, 5))
        return [array("b", [1, 2, 3])] * len(texts), 0, len(texts)

    monkeypatch.setattr(embed_fill, "_embed_fill", embed)
    assert _sync()["state"] == "stale"
    assert not env.es.writes and not env.es.metas


def test_reindex_during_embedding_is_held(env, monkeypatch):
    def embed(_world, texts, *_a, **_kw):
        env.es.meta["ingest_no"] = 8
        return [array("b", [1, 2, 3])] * len(texts), 0, len(texts)

    monkeypatch.setattr(embed_fill, "_embed_fill", embed)
    assert _sync()["reason"] == "index_changed"
    assert not env.es.writes


def test_destination_change_stops_before_sending(env, monkeypatch):
    answers = iter([dict(EC), {**EC, "url": "http://localhost:2"}])
    monkeypatch.setattr(ocr_index_vectors, "destination", lambda _meta: next(answers))
    assert _sync()["reason"] == "embed_config_changed"
    assert not env.sent


def test_other_publication_hash_is_stale(env):
    env.items = [_item("文字", "c1", digest="sha256:" + "e" * 64)]
    assert _sync()["state"] == "stale"
    assert not env.sent


@pytest.mark.parametrize("bad", [
    {"text": " "}, {"page": 0}, {"page": True}, {"chunk_id": None}, {"image": "/srv/secret.png"}, {"image": "../x.png"},
])
def test_invalid_chunk_stops_everything(env, bad):
    env.items[1] = {**env.items[1], **bad}
    result = _sync()
    assert (result["state"], result["reason"]) == ("failed", "ocr_chunks_invalid")
    assert not env.sent and not env.es.writes


@pytest.mark.parametrize("reply, state, reason", [
    ({"errors": True, "items": [{"index": {"status": 400}}]}, "failed", "bulk_errors"),
    ({"errors": True, "items": [{"index": {"status": 429}}]}, "held", "es_overloaded"),
])
def test_failed_write_is_rolled_back(env, reply, state, reason):
    before = {i: dict(d) for i, d in env.es.docs.items()}
    env.es.bulk_reply = reply
    result = _sync()
    assert (result["state"], result["reason"], result["indexed"]) == (state, reason, 0)
    assert env.es.docs == before and env.es.meta["doc_count"] == 2


def test_unconfirmed_rollback_is_repaired_by_next_call(env):
    env.es.bulk_reply = {"errors": True, "items": []}
    env.es.fail_delete = True
    assert _sync()["reason"] == "rollback_incomplete"
    assert env.es.meta["doc_count"] != len(env.es.docs)

    env.es.bulk_reply, env.es.fail_delete = None, False
    assert _sync()["state"] == "done"
    assert env.es.meta["doc_count"] == len(env.es.docs) == 4 and "ocr_pending" not in env.es.meta


def test_old_chunks_left_behind_are_reported_and_removed_next_time(env):
    _sync()
    env.items = [_item("直した文字", "c1")]
    env.es.fail_delete = True
    result = _sync()
    assert (result["state"], result["reason"]) == ("failed", "old_delete_failed")
    assert env.es.meta["doc_count"] == len(env.es.docs)

    env.es.fail_delete = False
    assert _sync()["state"] == "done"
    assert [d["text"] for d in env.es.ocr().values()] == ["直した文字"]


def test_unexplained_count_mismatch_is_not_covered_up(env):
    env.es.meta["doc_count"] = 9
    assert _sync()["reason"] == "index_count_mismatch"
    assert env.es.meta["doc_count"] == 9 and not env.es.writes


def test_marker_on_foreign_id_is_never_deleted(env):
    env.es.docs["foreign"] = {"doc_id": REL, "text": "x", "extraction_method": ocr_index_chunks.METHOD}
    env.es.meta["doc_count"] = 3
    assert _sync()["reason"] == "ocr_marker_conflict"
    assert "foreign" in env.es.docs


def test_index_of_other_sources_is_held(env):
    env.es.meta["content_sig"] = "other"
    assert _sync()["reason"] == "index_stale"


def test_busy_world_is_held(env, monkeypatch):
    @contextlib.contextmanager
    def busy(_world, *, timeout_ms=None):
        raise LockNotAvailable
        yield

    monkeypatch.setattr(store, "world_lock", busy)
    assert _sync()["reason"] == "world_busy"
    assert not env.es.writes


@pytest.mark.parametrize("job", ["", "ocr:", "ingest:3", None])
def test_job_must_be_ocr(env, job):
    assert ocr_index.sync_document(WORLD, REL, job=job)["reason"] == "invalid_job"
    assert env.checks == 0


def test_error_text_is_not_logged(env, monkeypatch, caplog):
    def broken(*_a, **_kw):
        raise RuntimeError("一頁の文字 http://secret.example")

    monkeypatch.setattr(ocr_index_store, "body_texts", broken)
    with caplog.at_level(logging.DEBUG):
        assert _sync() == {"state": "failed", "reason": "unexpected_error", "indexed": 0, "bytes_added": 0}
    assert "一頁の文字" not in caplog.text and "secret.example" not in caplog.text and REL not in caplog.text
