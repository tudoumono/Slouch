"""ベクトルの欠けた索引を公開してよい場合の境目（送信も ES も全部差し替え・外部へは送らない）。"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from sherpa.es import build, bulk, doc_replace, embed_fill, partial

EC = {"provider": "ollama", "url": "http://embed.invalid", "model": "m", "key": "dummy", "dim": 4, "batch": 8}
VEC = [1.0, 0.5, 0.25, 0.125]


@pytest.fixture(autouse=True)
def memory(monkeypatch):
    """プロセスの間だけ持つ記録を空にし、後回しでない回にする。キーは文そのもの。"""
    for name in ("_isolated_at", "_embed_failed_at", "_destination_failed_at"):
        monkeypatch.setattr(embed_fill, name, {})
    monkeypatch.setattr(build.embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(embed_fill.embed_cache, "_chunk_key", lambda ec, text: text)


@pytest.mark.parametrize("refused, filled, wide", [
    (0, 0, False), (1, 0, True), (1, 1, False), (2, 2, True), (3, 17, False),
    (10, 11, False), (11, 99, True), (11, 1000, False), (100, 900, True),
])
def test_wide_refusal_is_not_individual(refused, filled, wide):
    assert embed_fill.refused_widely(refused, filled) is wide


def test_fill_records_skipped_isolated_keys(monkeypatch):
    monkeypatch.setattr(embed_fill, "_check_target", lambda *a: (None, None))
    monkeypatch.setattr(embed_fill.embed_cache, "_embed_cache_lookup_batch", lambda world, keys, dim, **k: {"a": VEC})
    embed_fill._mark_isolated("w", EC, ["bad"])
    guard = embed_fill._EmbedGuard("w")

    vectors, reused, embedded = embed_fill._embed_fill("w", ["a", "bad"], EC, guard, rebuild=True)

    assert vectors == [VEC, None] and (reused, embedded) == (1, 0)
    assert guard.isolated == {"bad"}


def test_rebuild_stops_when_saved_vectors_cannot_be_read_back(monkeypatch):
    monkeypatch.setattr(embed_fill.embed_cache, "_embed_cache_write_batch", lambda *a: None)
    monkeypatch.setattr(embed_fill.embed_cache, "_lookup_local", lambda *a, **k: {})

    with pytest.raises(embed_fill.EmbedCacheWriteFailed):
        embed_fill._save_group("w", EC, {"a": VEC}, {"a": VEC}, True)
    assert embed_fill._save_group("w", EC, {"a": VEC}, {"a": VEC}, False) == {"a": VEC}


@pytest.mark.parametrize("deferred, unexplained", [(False, 1), (True, 0)])
def test_pass2_separates_isolated_and_unknown_gaps(monkeypatch, deferred, unexplained):
    monkeypatch.setattr(bulk.embedding_choice, "deferred", lambda: deferred)
    monkeypatch.setattr(bulk.checkpoints, "_stop_point", lambda: None)
    monkeypatch.setattr(bulk.checkpoints, "_write_space_point", lambda *a, **k: None)
    monkeypatch.setattr(bulk.embed_cache, "_embed_cache_lookup_batch", lambda *a, **k: {"a": VEC})
    monkeypatch.setattr(bulk.embed_keep, "deferred_hits", lambda *a: {"a": VEC})
    sender = bulk._StreamingBulkSender("w", "idx")
    monkeypatch.setattr(sender, "send_group", lambda *a: True)
    sender.isolated = {"bad"}
    try:
        assert bulk._flush_doc_group(sender, "w", ["1", "2", "3", "4"], [{}, {}, {}, {}], ["a", "bad", "lost", "csv"],
                                     [False, False, False, True], EC, True)
    finally:
        sender.close()

    assert (sender.with_vectors, sender.missing, sender.unexplained) == (1, 2, unexplained)


@pytest.fixture
def rebuild(monkeypatch):
    """`rebuild(isolated=, embedded=, sender=)` で `_index_world` を流す。`rebuild.opened` は物理索引を作ろうとしたか。"""
    state = SimpleNamespace(opened=False)

    def run_with(*, isolated=(), embedded=0, **sender):
        def embed_pass(world, docs, feed, progress, run, guard, advance=None):
            assert guard.isolated is run.isolated
            run.isolated.update(isolated)
            run.embedded_total = embedded

        def opened(self, refs):
            state.opened = True
            self.sender = SimpleNamespace(**{"failed": False, "missing": 0, "unexplained": 0, "with_vectors": 0, **sender})

        monkeypatch.setattr(build, "_embed_pass", embed_pass)
        monkeypatch.setattr(build._Writer, "open", opened)
        return build._index_world("w", None, None, None, None)

    monkeypatch.setattr(build.checkpoints, "_stop_point", lambda: None)
    monkeypatch.setattr(build.base, "available", lambda: True)
    monkeypatch.setattr(build.base, "_settings", lambda settings: {})
    monkeypatch.setattr(build.base, "_embed_system_settings_snapshot", lambda: {})
    monkeypatch.setattr(build.es_publish, "resolve_embed_target", lambda *a: (EC, None, False))
    monkeypatch.setattr(build.es_publish, "check_rebuild_start", lambda *a: None)
    monkeypatch.setattr(build.es_publish, "check_staged_volume", lambda *a: None)
    monkeypatch.setattr(build.recovery_context, "attach", lambda world, ec: ec)
    monkeypatch.setattr(build.worlds, "derived_rag_dir", lambda world: None)
    monkeypatch.setattr(build.worlds, "world_dir", lambda world: None)
    monkeypatch.setattr(build.rag_chunks, "_rag_chunk_source_exts", lambda: ())
    monkeypatch.setattr(build.corpus_docs, "world_documents", lambda *a, **k: [])
    monkeypatch.setattr(build.doc_feed, "DocFeed", lambda *a, **k: None)
    monkeypatch.setattr(build, "_settle_last_switch", lambda *a: None)
    monkeypatch.setattr(build, "_settle_embed_cache", lambda *a: True)
    monkeypatch.setattr(build, "_bulk_pass", lambda writer: (1, 1, [], {}))
    monkeypatch.setattr(build, "_confirm_and_swap", lambda *a: (None, "held"))
    return SimpleNamespace(run=run_with, state=state)


def test_rebuild_stops_before_building_when_everything_is_refused(rebuild):
    embed_fill._mark_isolated("w", EC, ["a", "b"])

    result, held = rebuild.run(isolated={"a", "b"})

    assert held is None and result["error"] == "embedding_incomplete" and not rebuild.state.opened
    assert not embed_fill.any_isolated("w")   # 設定を直した後の回で送り直せる
    assert "w" in embed_fill._embed_failed_at


def test_rebuild_does_not_publish_unknown_gaps(rebuild):
    result, held = rebuild.run(embedded=100, missing=1, unexplained=1, with_vectors=99)

    assert held is None and result["error"] == "embedding_incomplete" and result["embed_failed"] == 1
    assert "w" in embed_fill._embed_failed_at


def test_rebuild_judges_refusals_again_by_chunks(rebuild):
    """同じ文の断片が多ければ、文の種類では少なくても索引の欠けは広い。"""
    result, held = rebuild.run(isolated={"bad"}, embedded=50, missing=50, with_vectors=50)

    assert held is None and result["error"] == "embedding_incomplete"


def test_rebuild_publishes_individual_gaps(rebuild):
    assert rebuild.run(isolated={"bad"}, embedded=100, missing=1, with_vectors=100) == (None, "held")


def test_rebuild_keeps_explicit_deferral(rebuild, monkeypatch):
    monkeypatch.setattr(build.embedding_choice, "deferred", lambda: True)
    assert rebuild.run(missing=5) == (None, "held")


@pytest.mark.parametrize("deferred", [False, True])
def test_report_marks_individual_gaps_as_partial_failure(monkeypatch, deferred):
    monkeypatch.setattr(build.embedding_choice, "deferred", lambda: deferred)
    run = build._EmbedRun(EC, had_eligible=True, eligible_chunks=10)

    report = build._rag_report([], SimpleNamespace(missing=1), run)

    assert report["vectors_missing"] == 1 and report.get("embed_partial_failure", False) is not deferred


@pytest.fixture
def send_new(monkeypatch):
    """`send_new([(ベクトル無し, ベクトルあり, 前から欠けていたか)], whole)` で、送り終えた後の判定だけを流す。"""
    class Sender:
        failed, error = False, None

        def __init__(self, world, idx):
            pass

        def finish(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(doc_replace.bulk, "_StreamingBulkSender", Sender)
    monkeypatch.setattr(doc_replace.checkpoints, "watch_recovery", lambda ec: nullcontext())
    monkeypatch.setattr(doc_replace, "_send_each", lambda *a: None)

    def run(docs, whole=True):
        plan = doc_replace._Plan(whole=whole, docs=[
            doc_replace._DocPlan(f"{n}.md", Path(f"{n}.md"), missing=m, vectors=v, known_gap=known)
            for n, (m, v, known) in enumerate(docs)])
        return doc_replace._send_new("w", "idx", EC, plan)

    return run


@pytest.mark.parametrize("whole, error", [(True, "embedding_incomplete"), (False, "embedding_failed")])
def test_replacement_is_not_published_when_refused_widely(send_new, whole, error):
    embed_fill._mark_isolated("w", EC, ["bad"])
    assert send_new([(3, 0, False)], whole) == error
    assert not embed_fill.any_isolated("w")


def test_replacement_keeps_individual_and_known_gaps(send_new, monkeypatch):
    assert send_new([(1, 5, False)]) is None
    assert send_new([(1, 0, True), (0, 0, False)]) is None   # 前から欠けている文書は、ほかの文書の更新を止めない

    monkeypatch.setattr(doc_replace.embedding_choice, "deferred", lambda: True)
    assert send_new([(3, 0, False)]) is None


@pytest.mark.parametrize("error, counted", [("embedding_incomplete", 0), ("es_overloaded", 0), ("verify_failed", 1)])
def test_embedding_failure_does_not_lead_to_full_rebuild(monkeypatch, error, counted):
    noted = []
    monkeypatch.setattr(partial.es_marks, "note_failure", lambda *a, **k: noted.append(a))

    res = partial._noted("w", partial._Decision(mode="partial", src="idx"), None, {"error": error})

    assert res["error"] == error and len(noted) == counted


def test_documents_with_only_isolated_gaps_are_not_resent(monkeypatch):
    hits = [{"_source": {"doc_id": "bad.md", "text": "bad"}},
            {"_source": {"doc_id": "mixed.md", "text": "bad"}},
            {"_source": {"doc_id": "mixed.md", "text": "shown", "vector_text": "lost"}}]
    monkeypatch.setattr(partial.doc_replace, "_scroll_each", lambda idx, query, source, on_page: on_page(hits))
    embed_fill._mark_isolated("w", EC, ["bad"])

    assert partial._sendable_gap_rels("w", "idx", EC) == {"mixed.md"}
