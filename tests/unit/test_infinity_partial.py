"""Infinity の並列 2 以上での、部分更新（小さい文書をまとめて送る）とベクトルの足し直し（後ろのページを先に送る）の試験。
入口は `partial.update_world` と `missing_vectors.fill_missing_vectors`。偽物は ES・控えの表・設定の保存先・HTTP の 1 回の送信だけ。
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import threading
import urllib.error
from array import array
from types import SimpleNamespace

import pytest
from _es_partial_world import WORLD, Harness, fake_embed, seed_world
from test_embed_keep import _sent, _vec
from test_infinity_ahead import HEAD, _build, _put, _wait_ahead, many  # noqa: F401
from test_infinity_embedding import W, _defer_without_cache, env  # noqa: F401

from sherpa import embed_infinity, embeddings, infinity_recovery, llm, metering, recovery_store, store
from sherpa.es import bulk, checkpoints, doc_replace, embed_cache, embed_fill, embed_keep, missing_vectors
from sherpa.es import partial as es_partial
from sherpa.ingest import background
from sherpa.publication import binding


# ===== ベクトルの足し直し =====

@pytest.fixture(autouse=True)
def disk_space(monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 39, total=1 << 40))


@pytest.fixture(autouse=True)
def recovery_states(monkeypatch):
    """復旧の状態を試験ごとに手元へ置く。架空の `ingest:1` が、実際の PostgreSQL にある同じ番号のジョブの宛先と照合されたり、上書きしたりしないようにする。"""
    saved, lock = {}, threading.Lock()

    @contextlib.contextmanager
    def locked(job):
        with lock:
            yield

    # `infinity_recovery` は関数を名前で取り込んでいるので、保存先のモジュールと両方を差し替える。
    for module in (recovery_store, infinity_recovery):
        monkeypatch.setattr(module, "locked", locked)
        monkeypatch.setattr(module, "load", lambda job: dict(saved.get(job, {})))
        monkeypatch.setattr(module, "save", lambda job, data: saved.update({job: dict(data)}))
    return saved


def _record_run(monkeypatch, world: str) -> None:
    """`bind_run(1)` に対応する取り込みの記録。回復待ちの識別子は、製品の `recovery_context.job_of` がこの行から決める。"""
    rows = [{"id": 1, "status": "running", "extraction_snapshot": {}}]
    monkeypatch.setattr(store, "list_ingest_runs", lambda w, limit=50: rows[:limit] if w == world else [])


class _MissingEs:
    """足し直しが使う要求（件数・scroll・部分更新）に答え、ほかは元の偽の ES へ渡す。"""

    def __init__(self, es):
        self._other = es.req
        self.rows = dict(zip(es.ids[es.pub_name], es.published_bodies()))
        self.pages: list = []
        self.opened = self.closed = 0

    def missing(self) -> list:
        return [i for i, b in self.rows.items() if b.get("vector_status") == "missing"]

    def _page(self) -> dict:
        ids = self.pages.pop(0) if self.pages else []
        return {"_scroll_id": "s", "hits": {"hits": [{"_id": i, "_source": {"text": self.rows[i]["text"]}} for i in ids]}}

    def req(self, method, path, body=None, **kw):
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": 1 << 39}}}}}
        if path.endswith("/_stats/docs,store"):
            return {"_all": {"primaries": {"docs": {"count": len(self.rows)}, "store": {"size_in_bytes": 1 << 20}}}}
        if path.endswith("/_count"):
            return {"count": len(self.missing())}
        if "/_search?scroll=" in path:
            # 先頭を塞ぐ試験では、並行して書き込んだ順にかかわらず同じページを返す。
            ids = sorted(self.missing(), key=lambda i: self.rows[i]["text"])
            step = body["size"]
            self.pages = [ids[s:s + step] for s in range(0, len(ids), step)]
            self.opened += 1
            return self._page()
        if path == "/_search/scroll":
            if method == "DELETE":
                self.closed += 1
                return {}
            return self._page()
        if path.endswith("/_bulk"):
            lines = [json.loads(ln) for ln in body.strip().split("\n")]
            for act, doc in zip(lines[0::2], lines[1::2]):
                payload = doc["doc"]
                payload["embedding"] = array("b", bytes.fromhex(payload["embedding"])).tolist()
                self.rows[act["update"]["_id"]].update(payload)
            return {"errors": False, "items": [{"update": {"status": 200}} for _ in lines[0::2]]}
        return self._other(method, path, body, **kw)


@pytest.fixture
def lacking(many, monkeypatch):  # noqa: F811
    """Infinity の索引を作った後、埋め込みを後回しにして作り直し、24 件全部をベクトル無しにする。"""
    assert _build(many.slot).get("error") is None
    assert _defer_without_cache(many.env, many.slot)["vectors_missing"] == 24
    many.es = _MissingEs(many.env.es["B"])
    monkeypatch.setattr(many.env.es["B"], "req", many.es.req)
    for seen in (many.bodies, many.env.ok_texts, many.env.usage):
        seen.clear()
    many.peak = 0
    return many


def _fill(r) -> dict:
    embed_fill._embed_failed_at.clear()
    with binding.select(W, r.slot):
        return missing_vectors.fill_missing_vectors(W, ingest_no=int(r.env.es["B"].published.get("ingest_no") or 0))


def _assert_filled(r, count: int) -> None:
    """`count` 件がベクトルを持ち、どれも自分の文のベクトルである。開いた scroll は全部解放済み。"""
    filled = [b for b in r.es.rows.values() if "embedding" in b]
    assert len(filled) == count and len(r.es.missing()) == 24 - count
    for body in filled:
        assert body["vector_status"] == "ok" and body["embedding"] == embeddings.vector_to_es_bytes(_vec(body["text"], 4, 1))
    assert r.es.opened == r.es.closed


def test_fill_sends_the_following_pages_while_the_head_is_waiting(lacking, monkeypatch):
    def low(world):
        raise background.LowDiskStop(1)

    monkeypatch.setattr(checkpoints, "_space_point", low)   # 足し直しは空きの確認で止めない
    crossed = []
    lacking.on_head = lambda: crossed.append(_wait_ahead(lacking))
    assert _fill(lacking) == {"available": True, "filled": 24, "missing": 0}
    assert crossed == [True] and lacking.peak == 2
    assert sorted(_sent(lacking.env)) == sorted(lacking.texts.values())
    _assert_filled(lacking, 24)


def test_fill_writes_cached_vectors_and_takes_them_off_the_kept_list(lacking):
    cached = [f"本文{i:02d}" for i in range(4, 10)]
    _put(lacking.slot, cached, mark=False)
    with binding.select(W, lacking.slot):
        conn = embed_cache._embed_cache_connect(W, create=True)
        with conn:
            conn.execute(embed_cache._KEPT_DDL)
            conn.execute(f"INSERT INTO kept SELECT key FROM {conn.table}")
        conn.close()
        assert embed_keep.kept_status(W)["kept"] == 6
    assert _fill(lacking) == {"available": True, "filled": 24, "missing": 0}
    assert sorted(_sent(lacking.env)) == sorted(set(lacking.texts.values()) - set(cached))
    _assert_filled(lacking, 24)
    with binding.select(W, lacking.slot):
        assert embed_keep.kept_status(W)["kept"] == 0


def test_fill_leaves_only_the_failed_page_missing_and_can_be_retried(lacking):
    lacking.on_head = lambda: _wait_ahead(lacking)
    lacking.fail = "本文04"
    assert _fill(lacking) == {"available": True, "filled": 22, "missing": 2}
    assert sorted(lacking.es.rows[i]["text"] for i in lacking.es.missing()) == ["本文04", "本文05"]
    _assert_filled(lacking, 22)
    lacking.fail = None
    lacking.env.ok_texts.clear()
    assert _fill(lacking) == {"available": True, "filled": 2, "missing": 0}
    assert sorted(_sent(lacking.env)) == ["本文04", "本文05"]
    _assert_filled(lacking, 24)


def test_fill_gives_up_on_a_dead_destination_and_recovers(lacking):
    def refuse(texts):
        if any(t.startswith("本文") for t in texts):
            raise urllib.error.HTTPError("https://gpu.internal", 401, "", {}, io.BytesIO())

    lacking.on_request = refuse
    assert _fill(lacking) == {"available": True, "filled": 0, "missing": 24}
    assert "本文23" not in lacking.bodies and lacking.active == 0
    _assert_filled(lacking, 0)
    lacking.on_request = lambda texts: None
    assert _fill(lacking)["filled"] == 24
    _assert_filled(lacking, 24)


def test_fill_never_writes_vectors_of_a_replaced_model(lacking):
    lacking.env.swap_on = "本文08"
    result = _fill(lacking)
    assert result["error"] == "embed_model_mismatch" and result["missing"] == 24 - result["filled"]
    _assert_filled(lacking, result["filled"])


def test_stop_request_while_waiting_for_the_head_releases_the_scroll_and_resumes(lacking, monkeypatch):
    monkeypatch.setattr(background, "_stop_event", threading.Event())
    _record_run(monkeypatch, W)
    collecting, collect = threading.Event(), embed_fill._Sending.collect

    def note(sending, metrics):
        collecting.set()
        return collect(sending, metrics)

    def on_head():
        assert collecting.wait(3)
        with lacking.changed:
            assert lacking.changed.wait_for(lambda: "本文02" in lacking.bodies, timeout=3)
        background.request_stop()

    def on_request(texts):
        if "本文02" in texts:   # 2 本目も送信中のまま停止要求を受ける
            background._stop_event.wait(3)

    lacking.on_head, lacking.on_request = on_head, on_request
    monkeypatch.setattr(embed_fill._Sending, "collect", note)
    background.bind_run(1)
    try:
        with pytest.raises(background.StopRequested):
            _fill(lacking)
        assert {t for t in lacking.bodies if t.startswith("本文")} == {HEAD, "本文01", "本文02", "本文03"}
        assert lacking.active == 0
        _assert_filled(lacking, 0)
        background._stop_event.clear()
        lacking.on_head, lacking.on_request = lambda: None, lambda texts: None
        assert _fill(lacking)["filled"] == 24
        _assert_filled(lacking, 24)
    finally:
        background.unbind_run()


@pytest.mark.parametrize("stopped_at, written", [("response", 20), ("bulk", 22)])
def test_stop_request_after_the_last_page_is_read_writes_nothing_more(lacking, monkeypatch, stopped_at, written):
    """最後のページ（本文22・23）はキャッシュにある。その前のページの応答待ち・書き込みの間に停止要求が来たら、次を書かずに止まる。"""
    monkeypatch.setattr(background, "_stop_event", threading.Event())
    _record_run(monkeypatch, W)
    _put(lacking.slot, ["本文22", "本文23"], mark=False)
    collecting, collect, req = threading.Event(), embed_fill._Sending.collect, lacking.es.req

    def note(sending, metrics):
        if "本文20" in sending.texts:
            collecting.set()
        return collect(sending, metrics)

    def on_request(texts):
        if "本文20" in texts:   # 全ページを読み終えて、この応答を待ち始めるまで答えない
            assert collecting.wait(3)
            if stopped_at == "response":
                background.request_stop()

    def stop_after_bulk(method, path, body=None, **kw):
        result = req(method, path, body, **kw)
        if stopped_at == "bulk" and path.endswith("/_bulk") and len(lacking.es.missing()) == 2:
            background.request_stop()
        return result

    lacking.on_request = on_request
    monkeypatch.setattr(embed_fill._Sending, "collect", note)
    monkeypatch.setattr(lacking.env.es["B"], "req", stop_after_bulk)
    background.bind_run(1)
    try:
        with pytest.raises(background.StopRequested):
            _fill(lacking)
        assert lacking.active == 0
        _assert_filled(lacking, written)
        background._stop_event.clear()
        lacking.on_request = lambda texts: None
        assert _fill(lacking) == {"available": True, "filled": 24 - written, "missing": 0}
        _assert_filled(lacking, 24)
    finally:
        background.unbind_run()


# ===== 部分更新 =====

DOCS = 60


@pytest.fixture
def small(monkeypatch, tmp_path):
    """資料フォルダを一度入れた後に、小さい文書を 60 件足した所。部分更新は並列 2・1 要求 5 件（決まった文 3 件を含む）で流す。"""
    embed = embeddings.embed
    h = Harness(monkeypatch, tmp_path)
    ec = {"provider": "infinity", "url": "https://gpu.internal:7997", "model": "demo/new", "dim": 8, "parallel": 1, "batch": 5}
    r = SimpleNamespace(h=h, ec=ec, calls=[], requests=[], jobs=set(), rejected=(), on_request=lambda: None)

    def once(texts, c, timeout=0):
        docs = [t for t in texts if t not in embed_keep.REF_TEXTS]
        r.requests.append(docs)
        if docs:
            r.jobs.add(c.get("_recovery_job"))
            r.on_request()
        if set(docs) & set(r.rejected):
            raise urllib.error.HTTPError(c["url"], 400, "bad", {}, io.BytesIO(b"{}"))
        return fake_embed(texts, c)

    def counted(texts, c, **kw):
        if list(texts) != list(embed_keep.REF_TEXTS):
            r.calls.append(list(texts))
        return embed(texts, c, **kw)

    monkeypatch.setattr(embeddings, "cfg", lambda settings=None, **kw: dict(ec))
    monkeypatch.setattr(embeddings, "embed", counted)
    # 取り込みの run の中の送信（`infinity_recovery`）は `_embed_batch_once` を通らない。どちらの経路も最後に呼ぶ所を差し替える。
    monkeypatch.setattr(embed_infinity, "send", once)
    monkeypatch.setattr(llm, "urlopen_no_redirect", lambda *a, **k: pytest.fail("実際の HTTP 送信に届きました"))
    monkeypatch.setattr(metering, "record", lambda *a, **k: None)
    monkeypatch.setattr(es_partial, "CHANGED_DOCS_MAX", 100)
    embed_fill._embed_failed_at.clear()
    seed_world(h.world, n_text=3, n_office=2)
    assert h.update("sig0").get("error") is None
    for i in range(DOCS):
        h.world.text(f"手順/小{i:02d}.md", [f"小資料 {i:02d}"])
    ec["parallel"] = 2
    r.calls.clear()
    r.requests.clear()
    r.jobs.clear()
    return r


def _update(r, sig: str) -> tuple[dict, list]:
    progress: list = []
    r.h.use(r.h.es, r.h.marks)
    return es_partial.update_world(WORLD, content_sig=sig, row=r.h.row, progress=lambda *a: progress.append(a)), progress


def _assert_same_as_rebuild(r, sig: str) -> None:
    r.ec["parallel"] = 1
    assert r.h.es.chunks() == r.h.rebuild(sig).chunks()


def test_small_documents_are_embedded_in_one_call(small):
    res, progress = _update(small, "sig1")
    assert res.get("error") is None and res["update"]["mode"] == "partial" and res["embedded"] == DOCS
    assert [len(texts) for texts in small.calls] == [DOCS]
    assert progress == [(n, DOCS) for n in range(1, DOCS + 1)]
    _assert_same_as_rebuild(small, "sig1")


def test_serial_sending_keeps_one_call_per_document(small):
    small.ec["parallel"] = 1
    res, progress = _update(small, "sig1")
    assert res.get("error") is None and [len(texts) for texts in small.calls] == [1] * DOCS
    assert progress == [(n, DOCS) for n in range(1, DOCS + 1)]


def test_rejected_documents_do_not_cost_the_others_their_vectors(small):
    small.rejected = ("小資料 00", "小資料 01")
    res, progress = _update(small, "sig1")
    assert res.get("error") is None and res["vectors_missing"] == 2 and res["embed_metrics"]["bundle_count"] == DOCS
    assert {b["text"] for b in small.h.es.chunks().values() if b.get("vector_status") == "missing"} == set(small.rejected)
    assert progress[-1] == (DOCS, DOCS)
    small.rejected = ()
    embed_fill._embed_failed_at.clear()
    res, _progress = _update(small, "sig2")
    assert res["update"]["resend"] == 2 and "vectors_missing" not in res
    _assert_same_as_rebuild(small, "sig2")


def test_stop_request_during_a_bundle_discards_the_clone_and_resumes(small, monkeypatch, recovery_states):
    monkeypatch.setattr(background, "_stop_event", threading.Event())
    from test_infinity_embedding import KEY, NEW, URL, _registry

    assert (small.ec["url"], small.ec["model"]) == (URL, NEW)
    # 取り込みの run の中の送信は回復待ちの識別子を持つ。接続先の登録を読み直す所が実際の保存先へ届かないようにする。
    system = {"ollama_allowlist": ["gpu.internal:7997"], "ai_registry": {URL: _registry("検索用")},
              "infinity_keys": {URL: {"key": KEY, "mark": "a"}}}
    monkeypatch.setattr(store, "_read_system_settings_fresh", lambda *a, **k: dict(system))
    _record_run(monkeypatch, WORLD)
    # 一時的な障害は起こさないので、復旧待ちに入ったら失敗にする。
    monkeypatch.setattr(infinity_recovery, "_pause", lambda seconds: pytest.fail(f"復旧待ちに入りました: {recovery_states}"))
    small.on_request = background.request_stop
    es = small.h.es
    live, names, before = es.aliases[es.alias], list(es.indices), dict(es.chunks())
    background.bind_run(1)
    try:
        with pytest.raises(background.StopRequested):
            res, _progress = _update(small, "sig1")
            pytest.fail(f"停止せずに戻りました: {res}・送信 {small.requests}")   # 失敗の名前が無いと、送信前の失敗と停止の取りこぼしを区別できない
        assert 0 < sum(map(len, small.requests)) <= 4   # 送信中だった 2 本まで（1 本 2 件）
        assert list(es.indices) == names and es.aliases[es.alias] == live and es.chunks() == before
        small.on_request = lambda: None
        background._stop_event.clear()
        res, _progress = _update(small, "sig1")
        assert res.get("error") is None and res["update"]["mode"] == "partial"
        assert small.jobs == {"ingest:1"}   # 停止も再開も、復旧待ちの付いた送信の経路を通った
        assert set(recovery_states) == {"ingest:1"}   # 宛先の照合も、同じジョブの手元の状態に対して行われた
        _assert_same_as_rebuild(small, "sig1")
    finally:
        background.unbind_run()


def test_bundles_read_one_document_at_a_time_within_the_limits(monkeypatch):
    texts = {"a": ["aa", "aa"], "b": ["aa"], "c": [], "d": ["aa"], "e": ["x" * 30], "f": ["aa"]}
    reading = []

    def reader(world, doc, plan):
        def chunks():
            assert reading == []
            reading.append(doc.rel)
            for i, t in enumerate(texts[doc.rel]):
                yield f"{doc.rel}{i}", {"text": t}, t, False
            reading.clear()
        return chunks(), None

    monkeypatch.setattr(doc_replace, "_chunk_reader", reader)
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 3)
    monkeypatch.setattr(bulk, "_ES_BULK_BATCH_MAX_BYTES", 20)
    plan = doc_replace._Plan(docs=[doc_replace._DocPlan(rel, None) for rel in texts], whole=True)
    got = [([(doc.rel, [c[0] for c in chunks]) for doc, chunks in parts], finished)
           for parts, finished in doc_replace._bundles("w", plan)]
    assert got == [([("a", ["a0", "a1"]), ("b", ["b0"])], 3), ([("d", ["d0"])], 4), ([("e", ["e0"])], 5), ([("f", ["f0"])], 6)]

def test_explicit_fill_stops_before_sending_when_disk_low(lacking, monkeypatch):
    from sherpa import embedding_choice

    def low(world):
        raise background.LowDiskStop(1)

    monkeypatch.setattr(checkpoints, "_space_point", low)
    before = list(lacking.env.sent)
    with embedding_choice.selected("fill"), pytest.raises(background.LowDiskStop):
        _fill(lacking)
    assert lacking.env.sent == before
