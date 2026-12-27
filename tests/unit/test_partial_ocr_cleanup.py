"""部分更新で、本文の無い画像の古い OCR の断片を複製に残さない（`es.partial`・`es.ocr_carry`）。ES・PostgreSQL には接続しない。"""
from __future__ import annotations

import hashlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from sherpa.es import doc_replace, embed_cache, ocr_carry, partial
from sherpa.ingest import ocr_text_sync
from sherpa.publication import binding
from sherpa.store import db, ocr_documents

WORLD = "w"
EC = {"provider": "p", "model": "m", "dim": 4}
FILLERS = [f"d{i}.txt" for i in range(30)]
IMAGES = ["gone.png", "same.png", "updated.png"]


def _match(query: dict, src: dict) -> bool:
    (kind, arg), = query.items()
    if kind == "bool":
        assert set(arg) == {"filter"}
        return all(_match(q, src) for q in arg["filter"])
    if kind == "exists":
        return arg["field"] in src
    (name, value), = arg.items()
    return src.get(name) in value if kind == "terms" else src.get(name) == value


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _publication(rel: str) -> str:
    return _hash(f"publication {rel}")


def _ocr(rel: str) -> dict:
    return {f"ocrchunk:{rel}": {"doc_id": rel, "text": f"ocr {rel}", "extraction_method": "ocr_text", "embedding": "v",
                                "locator": {"publication_hash": _publication(rel)}}}


def _body(rel: str, version: str) -> dict:
    return {f"{rel}:{version}": {"doc_id": rel, "text": f"{version} {rel}"}}


def _published_index() -> dict:
    index: dict = {}
    for rel in ("a.pdf", "b.pdf", "c.pdf"):
        index.update(_body(rel, "old"))
        index.update(_ocr(rel))
    for rel in IMAGES:
        index.update(_ocr(rel))
    return index


def _ocr_records(sources: dict, updates: list) -> tuple:
    """原本の今のハッシュ、DB の `execute`、読み直し待ちの公開の記録を返す関数の組。"""
    def source_now(world, rel):
        return sources.get(rel, _hash(f"source {rel}"))

    def execute(sql, params):
        if not sql.startswith("SELECT"):
            updates.append(params)
            return None
        rows = [{"source_rel_path": rel, "publication_hash": _publication(rel), "source_content_hash": _hash(f"source {rel}")}
                for rel in params["rels"]]
        return SimpleNamespace(fetchall=lambda: rows)

    def awaiting_reread(world, rel):
        return {"published_seq": 1, "change_seq": 2, "published_hash": _publication(rel),
                "source_content_hash": source_now(world, rel)}

    return source_now, execute, awaiting_reread


def _save_vectors(index: dict) -> None:
    """埋め込み済みの断片のベクトルを、差し替えた置き場のキャッシュへ入れる。"""
    conn = embed_cache._embed_cache_connect(WORLD, create=True)
    with conn:
        conn.executemany(f"INSERT OR REPLACE INTO {conn.table}(key, vec) VALUES (?, ?)",
                         [("k:" + src["text"], b"\x01\x02\x03\x04") for src in index.values() if "embedding" in src])
    conn.close()


@pytest.fixture
def es(tmp_path, monkeypatch):
    """公開中の索引 A。a.pdf は不変、b.pdf は変更、c.pdf は削除（どれも本文と OCR）。
    画像 3 件は OCR だけで、gone.png は削除、same.png は不変、updated.png は差し替え済みで読み直しを待っている。
    `sources` は OCR を公開した時から変わった原本のハッシュ、`updates` は後追いの行への書き込み。"""
    root, cache = tmp_path / "docs", tmp_path / "cache"
    root.mkdir()
    cache.mkdir()
    for rel in ("a.pdf", "b.pdf", "same.png", "updated.png"):
        (root / rel).write_bytes(b"x")

    store = {"A": _published_index()}

    def scroll(idx, query, source, on_page):
        hits = [{"_id": i, "_source": dict(src)} for i, src in store[idx].items() if _match(query, src)]
        return bool(hits) and bool(on_page(hits))

    class Sender:
        failed, error = False, None

        def __init__(self, world, idx):
            self.idx = idx

        def send_group(self, ids, bodies, vectors):
            store[self.idx].update(zip(ids, bodies))
            return True

        def finish(self):
            return True

        def close(self):
            pass

    def reader(world, doc, plan):
        chunks = [] if doc.removed else [(i, src, src["text"], True) for i, src in _body(doc.rel, "new").items()]
        return iter(chunks), None

    def delete(idx, ids):
        for i in ids:
            del store[idx][i]

    old = {rel: SimpleNamespace(mark="1") for rel in ["a.pdf", "b.pdf", "c.pdf", *FILLERS]}
    current = {rel: ("2" if rel == "b.pdf" else "1", {"name": rel}) for rel in old if rel != "c.pdf"}

    sources = {"updated.png": _hash("replaced updated.png")}
    updates: list = []
    source_now, execute, awaiting_reread = _ocr_records(sources, updates)

    def patch(target, **values):
        for name, value in values.items():
            monkeypatch.setattr(target, name, value)

    patch(partial, _version_reason=lambda *a: None, _current_marks=lambda *a: (current, {}),
          _missing_vector_rels=lambda idx: set())
    patch(partial.es_marks, read=lambda world, row: SimpleNamespace(docs=old, index_name="A", failures=0))
    patch(partial.es_publish, drop_stale_physicals=lambda *a, **k: True, update_embed_target=lambda ec, meta: (EC, None),
          set_write_block=lambda *a: True)
    patch(partial.embeddings, cfg=lambda *a, **k: EC)
    patch(partial.embedding_choice, deferred=lambda: False)
    patch(partial.recovery_context, attach=lambda world, ec: ec)
    patch(partial.substage, begin=lambda *a, **k: None)
    patch(partial.base, available=lambda: True, _settings=lambda s: {}, _embed_system_settings_snapshot=lambda: {},
          _req=lambda *a, **k: {})
    patch(partial.indices, _alias_targets=lambda world: ["A"], doc_stats=lambda idx: (100, 0),
          count=lambda world, idx=None: len(store[idx or "A"]),
          query_count=lambda idx, query: sum(_match(query, src) for src in store[idx].values()),
          _index_meta=lambda world, idx=None: {"content_sig": "new", "doc_count": len(store[idx or "A"])})
    patch(partial.embed_fill, _EmbedGuard=lambda world: None)
    patch(partial.worlds, world_dir=lambda world: str(root), semantic_dir=lambda world: cache)
    patch(partial.checkpoints, _stop_point=lambda: None, _write_space_point=lambda *a, **k: None,
          watch_recovery=lambda ec: nullcontext())
    patch(doc_replace.embed_ahead, parallel_of=lambda ec: 1)
    patch(doc_replace.bulk, _StreamingBulkSender=Sender)
    patch(doc_replace, _scroll_each=scroll, _chunk_reader=reader, _delete_old=delete,
          _texts_by_id=lambda idx, ids: {i: store[idx][i]["text"] for i in ids},
          _text_used_elsewhere=lambda *a: False)
    patch(embed_cache, _chunk_key=lambda ec, text: "k:" + text)
    patch(ocr_carry.ocr_index_guard, _check_name=lambda world, rel: None)
    patch(ocr_text_sync, current_content_hash=source_now)
    patch(ocr_documents, publication_state=awaiting_reread)
    patch(db, _ensure=lambda: None, _connect=lambda: nullcontext(SimpleNamespace(execute=execute)))

    _save_vectors(store["A"])
    return SimpleNamespace(store=store, old=old, current=current, sources=sources, updates=updates)


def _replace(es):
    """道を決め、A の複製 B の中で入れ替える。"""
    dec = partial._decide(WORLD, "new", None)
    assert dec.mode == "partial"
    plan = partial._plan_of(WORLD, dec, None)
    es.store["B"] = dict(es.store["A"])
    assert doc_replace._fill_clone(WORLD, "A", "B", dec.ec, "new", plan) is None
    return dec, plan


def _ocr_rels(index: dict) -> set:
    return {src["doc_id"] for src in index.values() if src.get("extraction_method") == "ocr_text"}


def test_clone_drops_ocr_only_chunks_and_leaves_the_published_index(es):
    before = dict(es.store["A"])
    dec, _plan = _replace(es)
    assert (dec.ocr_only, dec.ocr_stale) == (["gone.png", "updated.png"], [])
    assert es.store["B"] == {**_body("a.pdf", "old"), **_ocr("a.pdf"), **_body("b.pdf", "new"), **_ocr("same.png")}
    assert es.store["A"] == before


def test_replaced_image_in_an_unchanged_document_drops_its_ocr(es):
    es.sources["a.pdf"] = _hash("replaced a.pdf")
    dec, _plan = _replace(es)
    assert dec.ocr_stale == ["a.pdf"] and "a.pdf" not in dec.changed
    assert _ocr_rels(es.store["B"]) == {"same.png"}


def test_image_only_update_drops_ocr_without_any_changed_document(es):
    es.old.pop("c.pdf")
    es.current["b.pdf"] = ("1", {"name": "b.pdf"})
    dec, plan = _replace(es)
    assert (dec.changed, dec.removed) == ([], [])
    assert [doc.rel for doc in plan.docs] == ["c.pdf", "gone.png", "updated.png"]
    assert _ocr_rels(es.store["B"]) == {"a.pdf", "b.pdf", "same.png"}


def test_vectors_are_released_only_for_deleted_sources(es):
    _dec, plan = _replace(es)
    assert set(plan.drop_keys) == {"k:ocr c.pdf", "k:ocr gone.png"}
    conn = embed_cache._embed_cache_connect(WORLD, create=False)
    try:
        saved = {row[0] for row in conn.execute("SELECT doc_id FROM ocr_keys")}
    finally:
        conn.close()
    assert saved == {"b.pdf", "updated.png"}


def test_remaining_images_are_queued_again(es, monkeypatch):
    monkeypatch.setattr(binding, "current", lambda *a: {"id": "g1"})
    _dec, plan = _replace(es)
    doc_replace._mark_ocr(WORLD, "B", plan)
    assert es.updates == [{"world": WORLD, "generation": "g1", "rels": ["b.pdf", "c.pdf", "gone.png", "updated.png"]}]


def test_many_ocr_only_images_do_not_force_a_full_rebuild(es):
    for i in range(100):
        es.store["A"].update(_ocr(f"scan{i}.png"))
    dec, _plan = _replace(es)
    assert len(dec.ocr_only) == 102
    assert dec.info() == {"mode": "partial", "changed": 2, "published": 33}
    assert _ocr_rels(es.store["B"]) == {"a.pdf", "same.png"}


def test_unreadable_ocr_defers_the_update(es, monkeypatch):
    def broken(*args):
        raise ValueError("incomplete_search")
    monkeypatch.setattr(doc_replace, "_scroll_each", broken)
    dec = partial._decide(WORLD, "new", None)
    assert (dec.mode, dec.reason) == ("deferred", "ocr_scan_failed")
