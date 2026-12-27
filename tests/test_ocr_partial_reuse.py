"""変わった文書が 10% 未満の部分更新で、OCR の断片と後追いの行が食い違わないこと。ES・PostgreSQL には接続しない。

道の決め方・計画・鍵の控え・後追いの行の戻しは本物を通し、索引の複製と付け替え・後追いの反映だけを辞書で代える。
"""
from __future__ import annotations

import errno
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from sherpa.es import build, doc_marks, doc_replace, embed_cache, ocr_carry, partial
from sherpa.ingest import ocr_text_sync
from sherpa.publication import binding
from sherpa.store import db, ocr_documents
from sherpa.store.es_marks import DocMark

WORLD = "w"
EC = {"provider": "p", "model": "m", "dim": 4}
DOCS = [f"d{n:02}.pdf" for n in range(30)]
SCAN = "scan.png"      # 変換結果の無い画像。文書の一覧にも控えにも載らない
TEXTS = {"d00.pdf": "zero", "d01.pdf": "one", SCAN: "scan"}


class Site:
    """原本のフォルダと、公開中の索引の OCR の断片 `ocr`・後追いの行の状態 `rows`・部分更新の控え `marks`。"""

    def __init__(self, root):
        self.root = root
        self.blocked: dict = {}        # {rel: 原本を見ようとしたときの errno}
        self.images: dict = {}         # {rel: 差し替えた画像}。原本のハッシュだけが変わり、印は変わらない
        self.ocr: dict = {}
        self.rows: dict = {}
        self.recorded: dict = {}       # 後追いの行の {rel: (公開のハッシュ, 原本のハッシュ)}
        self.ledger: dict = {}         # OCR の台帳
        self.texts = dict(TEXTS)
        self.res_map: dict = {}        # 今の重要度 {rel: 欄}
        self.baked: dict = {}          # 索引の OCR の断片に焼き込まれた重要度 {rel: 欄}
        self.scans = 0                 # OCR の断片の全件の scroll の回数
        self.replaced: list = []
        self.failures: list = []
        self.during_clone = lambda: None
        for rel in TEXTS:
            self.put_ocr(rel)
        self.marks = self.published()

    def source(self, rel):
        return f"sha256:{(self.root / rel).read_text()}+{self.images.get(rel, '')}"

    def put_ocr(self, rel):
        """今の原本を読んだ OCR を公開し、索引へ入れ終えた状態にする。"""
        self.ocr[rel] = [self.texts[rel]]
        self.rows[rel] = "done"
        self.baked[rel] = dict(self.res_map.get(rel) or {})
        self.recorded[rel] = ("p:" + self.texts[rel], self.source(rel))

    def current(self):
        return {path.name: ("m:" + path.read_text(), {"name": path.name})
                for path in sorted(self.root.glob("*.pdf")) if path.name not in self.blocked}

    def published(self):
        return {rel: DocMark(mark, True, None) for rel, (mark, _d) in self.current().items()}

    def update(self):
        self.replaced = []
        return partial.update_world(WORLD, content_sig="sig", row=SimpleNamespace(ingest_no=1))

    def follow_up(self):
        """待ちの行のうち、原本のある文書の断片を入れ直す。"""
        for rel, status in self.rows.items():
            if status == "pending" and (self.root / rel).exists():
                self.put_ocr(rel)


@pytest.fixture
def site(tmp_path, monkeypatch):
    root, cache = tmp_path / "docs", tmp_path / "cache"
    root.mkdir()
    cache.mkdir()
    for rel in [*DOCS, SCAN]:
        (root / rel).write_text("body of " + rel)
    built = Site(root)

    def put(module, **values):
        for name, value in values.items():
            monkeypatch.setattr(module, name, value)

    def scroll(idx, query, source, on_page):
        filters = query["bool"]["filter"]
        assert {"term": {"extraction_method": "ocr_text"}} in filters
        rels = next((f["terms"]["doc_id"] for f in filters if "terms" in f), None)
        built.scans += rels is None
        hits = [{"_id": f"{rel}:{text}",
                 "_source": {"doc_id": rel, "ext": ".x", "branch": "office", "top_scope": None, "scopes": ["s"], "text": text,
                             "extraction_method": "ocr_text", "chunk_id": "c1", **built.baked[rel],
                             "locator": {"page": 1, "publication_hash": "sha256:p:" + text}}}
                for rel, texts in built.ocr.items() if rels is None or rel in rels for text in texts]
        return on_page(hits) if hits else False

    def build_clone(world, src, ec, content_sig, plan, **kwargs):
        built.during_clone()
        assert doc_replace._keep_ocr_keys(world, src, ec, plan)
        built.replaced = [doc.rel for doc in plan.docs]
        built.clone = {rel: texts for rel, texts in built.ocr.items() if rel not in built.replaced}
        return "new", None

    def swap(*args):
        built.ocr = built.clone

    def record_marks(*args, **kwargs):
        built.marks = built.published()

    def execute(self, sql, params):
        assert "public.ocr_followups" in sql
        if sql.startswith("SELECT"):
            found = [{"source_rel_path": rel, "publication_hash": publication, "source_content_hash": source}
                     for rel, (publication, source) in built.recorded.items() if rel in params["rels"]]
            return SimpleNamespace(fetchall=lambda: found)
        assert "status='done'" in sql
        for rel, status in built.rows.items():
            if status == "done" and (params["rels"] is None or rel in params["rels"]):
                built.rows[rel] = "pending"

    def lstat(path, *args, _real=os.lstat, **kwargs):
        code = built.blocked.get(os.path.basename(str(path)))
        if code is not None:
            raise OSError(code, "unseen")
        return _real(path, *args, **kwargs)

    def rebuilt(*args, **kwargs):
        raise AssertionError("全体の作り直しへ移りました")

    put(ocr_carry.os, lstat=lstat)
    put(partial.worlds, world_dir=lambda world: root, semantic_dir=lambda world: cache)
    put(ocr_carry.ocr_index_guard, _check_name=lambda world, rel: None)
    put(partial.base, available=lambda: True, _settings=lambda *a: {}, _embed_system_settings_snapshot=dict)
    put(partial.embeddings, cfg=lambda *a, **k: dict(EC))
    put(partial.recovery_context, attach=lambda world, ec: ec)
    put(partial.embedding_choice, deferred=lambda: False)
    put(partial.es_publish, drop_stale_physicals=lambda *a, **k: True, set_write_block=lambda *a: True,
        update_embed_target=lambda ec, meta: (ec, None))
    put(partial.es_marks, read=lambda *a, **k: SimpleNamespace(index_name="idx", docs=built.marks, failures=0),
        note_failure=lambda *a, **k: built.failures.append(a))
    put(partial.indices, _alias_targets=lambda world: ["idx"], _index_meta=lambda *a: {"doc_count": 100},
        count=lambda *a: 100, doc_stats=lambda idx: (100, 0), _store_bytes=lambda targets: 0)
    put(partial.embed_fill, begin_run=lambda *a, **k: None, any_isolated=lambda world: False,
        _EmbedGuard=lambda world: None)
    put(partial.checkpoints, _stop_point=lambda: None, _replace_space_point=lambda *a, **k: None,
        _free_space_note=lambda world: None)
    put(partial.substage, begin=lambda *a, **k: None, end=lambda: None)
    put(partial, _version_reason=lambda *a: None, _missing_vector_rels=lambda idx: set(),
        _current_marks=lambda world, sig: (built.current(), built.res_map),
        _result=lambda *a: {"available": True})
    put(partial.importance, public_fields=lambda entry: dict(entry or {}))
    put(doc_replace, _scroll_each=scroll, _build_clone=build_clone, _swap_in=swap, _record_marks=record_marks)
    put(build, build_index=rebuilt)
    put(embed_cache, _chunk_key=lambda ec, text: "k:" + text)
    put(binding, current=lambda *a: {"id": "g1"})
    put(ocr_text_sync, current_content_hash=lambda world, rel: built.source(rel))
    put(ocr_documents, publication_state=lambda world, rel: built.ledger.get(rel))
    put(db, _ensure=lambda: None, _connect=lambda: nullcontext(type("Connection", (), {"execute": execute})()))

    conn = embed_cache._embed_cache_connect(WORLD, create=True)
    with conn:
        conn.executemany(f"INSERT INTO {conn.table}(key, vec) VALUES (?, ?)",
                         [("k:" + text, b"\x01\x02\x03\x04") for text in TEXTS.values()])
    conn.close()
    return built


def _kept_keys():
    conn = embed_cache._embed_cache_connect(WORLD, create=False)
    try:
        return {row[0] for row in conn.execute("SELECT key FROM ocr_keys")}
    finally:
        conn.close()


def _original_state(site):
    return site.ocr == {rel: [text] for rel, text in TEXTS.items()} and set(site.rows.values()) == {"done"}


def test_changed_doc_loses_only_its_own_ocr_and_gets_it_back(site):
    (site.root / "d00.pdf").write_text("changed")
    res = site.update()
    assert res["update"] == {"mode": "partial", "changed": 1, "published": len(DOCS)}
    assert site.replaced == ["d00.pdf"]
    assert site.ocr == {"d01.pdf": ["one"], SCAN: ["scan"]}
    assert site.rows == {"d00.pdf": "pending", "d01.pdf": "done", SCAN: "done"}
    assert _kept_keys() == {"k:zero"}
    site.follow_up()
    assert _original_state(site)


def test_unchanged_scan_survives_updates_without_a_followup(site):
    for _ in range(2):
        site.scans = 0
        assert "error" not in site.update()
        assert site.replaced == [] and _original_state(site)
        assert site.scans == 1


def test_changed_scan_is_dropped_and_taken_again(site):
    site.images[SCAN] = "swapped"
    assert "error" not in site.update()
    assert site.replaced == [SCAN] and SCAN not in site.ocr
    assert site.rows == {"d00.pdf": "done", "d01.pdf": "done", SCAN: "pending"}
    assert _kept_keys() == {"k:scan"}      # 同じ文字なら、埋め込みを送り直さない
    site.follow_up()
    site.update()
    assert site.replaced == [] and _original_state(site)


@pytest.mark.parametrize("before, after", [({}, {"importance": "high"}), ({"importance": "high"}, {}),
                                           ({"importance": "high"}, {"importance": "low"})])
def test_scan_takes_the_new_importance(site, before, after):
    site.baked[SCAN] = before
    site.res_map = {SCAN: after} if after else {}
    site.update()
    assert site.replaced == [SCAN] and site.rows[SCAN] == "pending"
    site.follow_up()
    site.update()
    assert site.replaced == [] and site.baked[SCAN] == after


@pytest.mark.parametrize("state, reason", [("STALE", None), ("HELD", "source_unconfirmed")])
def test_excluded_scan_is_dropped_but_unknown_rules_stop_the_update(site, monkeypatch, state, reason):
    guard = ocr_carry.ocr_index_guard

    def check(world, rel):
        if rel == SCAN:
            raise guard.Halt(getattr(guard, state), "name")

    monkeypatch.setattr(guard, "_check_name", check)
    assert site.update()["update"].get("reason") == reason
    if reason:
        assert site.replaced == [] and _original_state(site)
    else:
        assert site.replaced == [SCAN] and SCAN not in site.ocr and _kept_keys() == set()


@pytest.mark.parametrize("exists", [False, True])
def test_scan_with_unreadable_evidence_stops_the_update(site, monkeypatch, exists):
    monkeypatch.setattr(ocr_text_sync, "current_content_hash",
                        lambda world, rel: None if rel == SCAN else site.source(rel))
    monkeypatch.setattr(ocr_carry, "_evidence_exists", lambda world, rel: exists)
    res = site.update()
    if exists:
        assert res["update"]["reason"] == "ocr_scan_failed"
        assert site.replaced == [] and _original_state(site)
    else:
        assert site.replaced == [SCAN] and site.rows[SCAN] == "pending"


@pytest.mark.parametrize("rel", ["d00.pdf", SCAN])
@pytest.mark.parametrize("followed", [True, False])
def test_deleted_doc_returns_with_the_same_content(site, rel, followed):
    content = (site.root / rel).read_text()
    (site.root / rel).unlink()
    assert site.update()["update"]["mode"] == "partial"
    assert rel not in site.ocr and site.rows[rel] == "pending"
    assert "k:" + TEXTS[rel] not in _kept_keys()
    if followed:
        site.follow_up()
        assert rel not in site.ocr

    (site.root / rel).write_text(content)
    assert "error" not in site.update()
    site.follow_up()
    assert _original_state(site)


@pytest.mark.parametrize("rel", ["d00.pdf", SCAN])
@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOTCONN])
def test_unseen_original_stops_the_update_and_keeps_the_index(site, rel, code):
    site.blocked[rel] = code
    res = site.update()
    assert res["error"] == partial.UNREACHABLE
    assert res["update"]["reason"] == "source_unconfirmed"
    assert site.replaced == [] and site.failures == []
    assert _original_state(site)

    site.blocked.clear()
    assert "error" not in site.update()
    site.follow_up()
    assert _original_state(site)


def test_disconnected_folder_does_not_turn_into_a_full_rebuild(site):
    away = site.root.with_name("away")
    site.root.rename(away)
    assert site.update()["update"]["reason"] == "source_unconfirmed"
    assert _original_state(site)
    away.rename(site.root)
    assert "error" not in site.update()


def test_original_unseen_after_the_decision_stays_recoverable(site):
    (site.root / "d00.pdf").write_text("changed")
    site.during_clone = lambda: site.blocked.update({"d00.pdf": errno.ENOTCONN})
    assert "error" not in site.update()
    assert site.rows["d00.pdf"] == "pending" and "k:zero" in _kept_keys()
    site.blocked.clear()
    site.follow_up()
    assert _original_state(site)


def test_image_only_swap_drops_the_old_ocr_and_takes_the_new_one(site):
    site.images["d00.pdf"] = "swapped"
    res = site.update()
    assert res["update"] == {"mode": "partial", "changed": 0, "published": len(DOCS), "ocr_stale": 1}
    assert site.replaced == ["d00.pdf"]
    assert site.ocr == {"d01.pdf": ["one"], SCAN: ["scan"]}
    assert site.rows == {"d00.pdf": "pending", "d01.pdf": "done", SCAN: "done"}

    site.texts["d00.pdf"] = "new zero"
    site.follow_up()
    assert "ocr_stale" not in site.update()["update"]
    assert site.replaced == []
    assert site.ocr["d00.pdf"] == ["new zero"] and site.rows["d00.pdf"] == "done"


def test_many_image_swaps_do_not_turn_into_a_full_rebuild(site):
    swapped = DOCS[:len(DOCS) // 2]
    for rel in swapped:
        site.texts[rel] = "text of " + rel
        site.put_ocr(rel)
        site.images[rel] = "swapped"
    assert site.update()["update"]["ocr_stale"] == len(swapped)
    assert site.replaced == swapped and site.ocr == {SCAN: ["scan"]}


@pytest.mark.parametrize("published_seq, publication, dropped", [(2, "p:zero", False), (1, "p:zero", True), (2, "p:other", True)])
def test_ledger_decides_when_the_followup_row_is_gone(site, published_seq, publication, dropped):
    del site.recorded["d00.pdf"]
    site.ledger["d00.pdf"] = {"published_hash": publication, "source_content_hash": site.source("d00.pdf"),
                              "published_seq": published_seq, "change_seq": 2}
    site.update()
    assert ("d00.pdf" not in site.ocr) is dropped
    assert "d01.pdf" in site.ocr


def test_missing_evidence_drops_the_ocr(site, monkeypatch):
    monkeypatch.setattr(ocr_text_sync, "current_content_hash",
                        lambda world, rel: None if rel == "d00.pdf" else site.source(rel))
    assert site.update()["update"]["ocr_stale"] == 1
    assert site.ocr == {"d01.pdf": ["one"], SCAN: ["scan"]}


def test_unreadable_followup_rows_stop_the_update(site, monkeypatch):
    def broken(*args):
        raise RuntimeError("db")

    monkeypatch.setattr(ocr_carry, "_recorded_sources", broken)
    res = site.update()
    assert res["error"] == partial.UNREACHABLE and res["update"]["reason"] == "ocr_scan_failed"
    assert site.replaced == [] and _original_state(site)


def test_mark_follows_the_provenance_when_only_an_image_changed(tmp_path, monkeypatch):
    """本文の MD が同じでも、来歴（`.meta.json`）が変われば変わった文書になる。来歴も同じなら、印だけでは見分けられない。"""
    monkeypatch.setattr(doc_marks.doc_chunks, "_is_source_doc", lambda d: False)
    md, meta = tmp_path / "a.pdf.md", tmp_path / "a.pdf.md.meta.json"
    md.write_text("same text")
    meta.write_text('{"source": "1"}')

    def mark():
        return doc_marks.doc_mark(WORLD, {"name": "a.pdf", "md_path": str(md)}, None, frozenset(), {})

    before = mark()
    assert mark() == before
    meta.write_text('{"source": "2"}')
    assert mark() != before
