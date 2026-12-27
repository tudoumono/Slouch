"""個別の入力だけが拒まれたときの隔離と、それ以外の失敗での停止（送信は全部差し替え・外部へは送らない）。"""
import io
import threading
import urllib.error
from pathlib import Path

import pytest

from sherpa import embed_request, embeddings, metering
from sherpa.embed_request import ISOLATED, MISSED
from sherpa.es import build, doc_replace, embed_fill
from sherpa.ingest import background

VEC = [1.0, 0.5, 0.25, 0.125]


def _http(code):
    return urllib.error.HTTPError("", code, "", None, io.BytesIO())


def _config(provider="ollama", **extra):
    return {"provider": provider, "url": "http://embed.invalid", "model": "m", "key": "dummy", "dim": 4, "batch": 8, **extra}


@pytest.fixture
def wire(monkeypatch):
    """`wire.rule(texts)` が例外を返せば失敗、None なら成功する送信。`wire.calls` に送った文を残す。"""
    class Wire:
        calls: list = []
        rule = staticmethod(lambda texts: None)

    w = Wire()
    w.calls = []

    def once(texts, c, timeout=60):
        w.calls.append(list(texts))
        exc = w.rule(texts)
        if exc is not None:
            raise exc
        return [list(VEC) for _ in texts]

    monkeypatch.setattr(embed_request, "_embed_batch_once", once)
    monkeypatch.setattr(embed_request, "_sleep", lambda seconds: None)
    monkeypatch.setattr(metering, "record", lambda *a, **k: None)
    monkeypatch.setattr(background, "active_run_id", lambda: None)
    return w


def _embed(texts, c, isolation):
    """取り込みと同じ印を立てて送る。戻りは `(ベクトル群, 伝わった失敗)`。"""
    sink: list = []
    sink_token = embed_request._failure_sink.set(sink)
    token = embed_request._isolation.set(isolation)
    try:
        return embeddings.embed(texts, c), sink
    finally:
        embed_request._isolation.reset(token)
        embed_request._failure_sink.reset(sink_token)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_only_the_refused_input_is_isolated(wire, status):
    wire.rule = lambda texts: _http(status) if "bad" in texts else None
    isolation = embed_request.Isolation()
    texts = ["a", "b", "c", "bad", "e", "f", "g", "h"]

    out, sink = _embed(texts, _config(), isolation)

    assert out[3] is ISOLATED
    assert [v for i, v in enumerate(out) if i != 3] == [VEC] * 7
    assert not isolation.stopped and not sink
    assert len(wire.calls) <= 9   # 元の 1 回・決まった文が多くて 2 回・半分ずつが 6 回


@pytest.mark.parametrize("status", [400, 413, 422])
def test_common_refusal_stops_after_one_control(wire, status):
    wire.rule = lambda texts: _http(status)
    isolation = embed_request.Isolation()

    out, sink = _embed(["a", "b", "c", "d"], _config(), isolation)

    assert out is None and isolation.stopped and sink[0].status == status
    assert len(wire.calls) == 2


def test_single_input_needs_a_passing_control(wire):
    wire.rule = lambda texts: _http(400) if "bad" in texts else None
    assert _embed(["bad"], _config(), embed_request.Isolation())[0] == [ISOLATED]

    wire.rule = lambda texts: _http(400) if "bad" in texts else _http(401)
    isolation = embed_request.Isolation()
    assert _embed(["bad"], _config(), isolation)[0] is None
    assert isolation.stopped


def test_batch_level_refusal_keeps_vectors_but_stops(wire):
    wire.rule = lambda texts: _http(413) if len(texts) > 2 else None
    isolation = embed_request.Isolation()

    out, sink = _embed(["a", "b", "c", "d"], _config(), isolation)

    assert out == [VEC] * 4
    assert isolation.stopped and sink[0].status == 413


def test_unconfirmed_inputs_are_not_isolated_when_budget_runs_out(wire):
    wire.rule = lambda texts: _http(400) if "bad" in texts else None
    isolation = embed_request.Isolation(max_sends=2)   # 決まった文と、前半だけ

    out, sink = _embed(["a", "b", "c", "bad"], _config(), isolation)

    assert out == [VEC, VEC, MISSED, MISSED]
    assert isolation.stopped and sink
    assert len(wire.calls) == 3


def test_retries_while_probing_use_the_same_budget(wire):
    wire.rule = lambda texts: _http(400) if "bad" in texts else _http(503)
    isolation = embed_request.Isolation(max_sends=3)

    out, _sink = _embed(["bad"], _config(), isolation)

    assert out is None
    assert len(wire.calls) == 4


@pytest.mark.parametrize("exc", [TimeoutError(), ConnectionResetError(), urllib.error.URLError(TimeoutError()), _http(502), _http(504)])
def test_billed_send_with_unknown_delivery_is_not_repeated(wire, exc):
    wire.rule = lambda texts: exc
    isolation = embed_request.Isolation()

    out, sink = _embed(["a", "b"], _config("openai"), isolation)

    assert out is None and isolation.stopped and sink
    assert len(wire.calls) == 1


def test_billed_send_refused_before_delivery_is_retried(wire):
    failures = [urllib.error.URLError(ConnectionRefusedError())]
    wire.rule = lambda texts: failures.pop() if failures else None
    isolation = embed_request.Isolation()

    assert _embed(["a"], _config("openai"), isolation)[0] == [VEC]
    assert len(wire.calls) == 2 and not isolation.stopped


def test_sends_outside_ingest_are_unchanged(wire):
    failures = [ConnectionResetError()]
    wire.rule = lambda texts: failures.pop() if failures else None
    assert embeddings.embed(["a"], _config("openai")) == [VEC]
    assert len(wire.calls) == 2

    wire.rule = lambda texts: _http(400) if "bad" in texts else None
    wire.calls.clear()
    assert embeddings.embed(["a", "bad"], _config()) is None
    assert len(wire.calls) == 1


def test_parallel_failure_keeps_finished_batches(wire):
    started = threading.Event()

    def rule(texts):
        if "broken" in texts:
            assert started.wait(5)
            return _http(401)
        started.set()
        return None

    wire.rule = rule
    isolation = embed_request.Isolation()

    out, _sink = _embed(["broken", "ok"], _config(batch=1, parallel=2), isolation)

    assert out == [MISSED, VEC]
    assert isolation.stopped


def test_probing_does_not_send_base64_twice(monkeypatch):
    bodies = []

    def post(url, headers, body, timeout):
        bodies.append(body)
        raise _http(400)

    token = embed_request._probing.set(True)
    try:
        with pytest.raises(urllib.error.HTTPError):
            embed_request._post_embeddings(post, "http://probe.invalid", {}, {"input": ["x"]}, 1, "ollama")
    finally:
        embed_request._probing.reset(token)
    assert bodies == [{"input": ["x"]}]


@pytest.fixture
def store(wire, monkeypatch):
    """メモリ上の埋め込みキャッシュ。1 まとまり 4 件・キーは文そのもの。"""
    saved: dict = {}
    for name in ("_isolated_at", "_embed_failed_at", "_destination_failed_at"):
        monkeypatch.setattr(embed_fill, name, {})
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 4)
    monkeypatch.setattr(embed_fill, "_check_target", lambda *a: (None, None))
    monkeypatch.setattr(embed_fill.embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(embed_fill.embed_cache, "_chunk_key", lambda ec, text: text)
    for name in ("_embed_cache_lookup_batch", "_lookup_local"):   # 書いた後の読み直しは `_lookup_local` を直に呼ぶ
        monkeypatch.setattr(embed_fill.embed_cache, name,
                            lambda world, keys, dim, **k: {key: saved[key] for key in keys if key in saved})
    monkeypatch.setattr(embed_fill.embed_cache, "_embed_cache_write_batch", lambda world, new, q: saved.update(q))
    return saved


def test_fill_saves_good_inputs_and_does_not_resend_isolated(wire, store):
    wire.rule = lambda texts: _http(400) if "bad" in texts else None
    texts = ["a", "bad", "c", "d", "e", "f"]
    guard, metrics = embed_fill._EmbedGuard("w"), {}

    vectors, reused, embedded = embed_fill._embed_fill("w", texts, _config(), guard, metrics=metrics, rebuild=True)

    assert [v is None for v in vectors] == [False, True, False, False, False, False]
    assert set(store) == {"a", "c", "d", "e", "f"} and (reused, embedded) == (0, 5)
    assert metrics["isolated"] == 1 and "destination_failed" not in metrics
    assert guard.consecutive == 0

    wire.calls.clear()
    again: dict = {}
    vectors, reused, embedded = embed_fill._embed_fill("w", texts, _config(), embed_fill._EmbedGuard("w"), metrics=again)
    assert wire.calls == [] and vectors[1] is None and (reused, embedded) == (5, 0)
    assert again["isolated"] == 1


@pytest.mark.parametrize("status, sends", [(400, 2), (401, 1), (404, 1)])
def test_fill_stops_the_run_on_common_failure(wire, store, status, sends):
    wire.rule = lambda texts: _http(status)
    texts = [f"t{i}" for i in range(12)]
    guard, metrics = embed_fill._EmbedGuard("w"), {}

    embed_fill._embed_fill("w", texts[:8], _config(), guard, metrics=metrics, rebuild=True)
    embed_fill._embed_fill("w", texts[8:], _config(), guard, metrics=metrics, rebuild=True)

    assert len(wire.calls) == sends and guard.gave_up
    assert metrics["destination_failed"] == 12 and "isolated" not in metrics
    assert not store


def test_fill_keeps_paid_vectors_when_delivery_is_unknown(wire, store):
    wire.rule = lambda texts: TimeoutError() if "t2" in texts else None
    guard, metrics = embed_fill._EmbedGuard("w"), {}

    embed_fill._embed_fill("w", [f"t{i}" for i in range(8)], _config("openai", batch=2), guard, metrics=metrics, rebuild=True)

    assert set(store) == {"t0", "t1"} and len(wire.calls) == 2
    assert metrics["destination_failed"] == 6 and guard.gave_up


def test_rebuild_stops_when_vectors_cannot_be_saved(wire, store, monkeypatch):
    def full(*a):
        raise OSError("disk full")

    monkeypatch.setattr(embed_fill.embed_cache, "_embed_cache_write_batch", full)
    with pytest.raises(embed_fill.EmbedCacheWriteFailed):
        embed_fill._embed_fill("w", ["a"], _config("openai"), embed_fill._EmbedGuard("w"), rebuild=True)


class _Sender:
    error = None

    def send_group(self, ids, bodies, vectors):
        self.bodies, self.vectors = bodies, vectors
        return True


@pytest.mark.parametrize("whole, error", [(True, "embedding_incomplete"), (False, "embedding_failed")])
def test_partial_update_accepts_only_isolated_gaps(store, monkeypatch, whole, error):
    good = embeddings.quantize_vector(embeddings.to_vector(VEC))
    monkeypatch.setattr(doc_replace.checkpoints, "_write_space_point", lambda *a, **k: None)
    monkeypatch.setattr(doc_replace, "_embed", lambda *a: ([None, good], 0, 1))
    chunks = [("1", {"text": "bad"}, "bad", False), ("2", {"text": "a"}, "a", False)]

    def send():
        doc, sender = doc_replace._DocPlan("a.md", Path("a.md")), _Sender()
        plan = doc_replace._Plan(docs=[doc], whole=whole)
        return doc_replace._send_group("w", sender, _config(), [(doc, chunks)], plan), sender, plan

    assert send()[0] == error

    embed_fill._mark_isolated("w", _config(), ["bad"])
    result, sender, plan = send()
    assert result is None and plan.missing == 1 and plan.vectors == 1
    assert sender.bodies[0]["vector_status"] == "missing" and set(sender.vectors) == {1}


@pytest.mark.parametrize("measure, stops", [({"destination_failed": 1}, True), ({"isolated": 1}, False)])
def test_rebuild_publishes_only_isolated_gaps(monkeypatch, measure, stops):
    """公開中の索引にベクトルが無くても、入力のせいと確かめられない欠けがあれば物理索引を作らない。"""
    opened = {"error": "opened"}

    def embed_pass(world, docs, feed, progress, run, guard, advance=None):
        run.measure.update(measure)

    monkeypatch.setattr(build.checkpoints, "_stop_point", lambda: None)
    monkeypatch.setattr(build.base, "available", lambda: True)
    monkeypatch.setattr(build.base, "_settings", lambda settings: {})
    monkeypatch.setattr(build.base, "_embed_system_settings_snapshot", lambda: {})
    monkeypatch.setattr(build.embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(build.es_publish, "resolve_embed_target", lambda *a: (_config(), None, False))
    monkeypatch.setattr(build.es_publish, "check_rebuild_start", lambda *a: None)
    monkeypatch.setattr(build.es_publish, "check_staged_volume", lambda *a: None)
    monkeypatch.setattr(build.recovery_context, "attach", lambda world, ec: ec)
    monkeypatch.setattr(build.worlds, "derived_rag_dir", lambda world: None)
    monkeypatch.setattr(build.worlds, "world_dir", lambda world: None)
    monkeypatch.setattr(build.rag_chunks, "_rag_chunk_source_exts", lambda: ())
    monkeypatch.setattr(build.corpus_docs, "world_documents", lambda *a, **k: [])
    monkeypatch.setattr(build.doc_feed, "DocFeed", lambda *a, **k: None)
    monkeypatch.setattr(build, "_settle_last_switch", lambda *a: None)
    monkeypatch.setattr(build, "_embed_pass", embed_pass)
    monkeypatch.setattr(build, "_settle_embed_cache", lambda *a: True)
    monkeypatch.setattr(build._Writer, "open", lambda self, refs: opened)

    result, held = build._index_world("w", None, None, None, None)

    assert held is None
    assert (result["error"] == "embedding_incomplete") if stops else (result is opened)
