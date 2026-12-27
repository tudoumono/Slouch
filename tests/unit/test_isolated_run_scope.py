"""個別に拒まれた断片の記録は 1 つの実行の間だけ持ち、次の実行では送り直す（送信も ES も差し替え・外部へは送らない）。"""
import io
import urllib.error
from types import SimpleNamespace

import pytest
from test_infinity_ahead import HEAD, _build, _sent, env, many

from sherpa.es import build, doc_replace, embed_early, embed_fill, missing_vectors, partial
from sherpa.ingest import background

EC = {"provider": "infinity", "url": "http://embed.invalid", "model": "m", "dim": 4, "batch": 8, "parallel": 2}


@pytest.fixture(autouse=True)
def run(monkeypatch):
    """`run.id` が今の取り込みの実行の番号（None なら取り込みの外）。"""
    for name in ("_isolated_at", "_isolated_run", "_embed_failed_at", "_destination_failed_at"):
        monkeypatch.setattr(embed_fill, name, {})
    state = SimpleNamespace(id=None)
    monkeypatch.setattr(background, "active_run_id", lambda: state.id)
    monkeypatch.setattr(build.checkpoints, "_space_point", lambda world: None)   # 実機のディスクの空きに左右されない
    monkeypatch.setattr(build.recovery_context, "attach", lambda world, ec: ec)
    return state


def _refuse():
    raise urllib.error.HTTPError("https://gpu.internal", 400, "", {}, io.BytesIO())


def _build_with_refused_head(r):
    r.on_head = _refuse
    result = _build(r.slot)
    assert result.get("error") is None and result["vectors_missing"] == 1
    r.bodies.clear()
    r.env.ok_texts.clear()


@pytest.mark.parametrize("first, second", [(None, None), (1, 2)])
def test_next_run_sends_only_the_refused_text_again(many, run, first, second):
    run.id = first
    _build_with_refused_head(many)
    many.on_head, run.id = lambda: None, second

    result = _build(many.slot)

    assert result.get("error") is None and "vectors_missing" not in result
    assert _sent(many.env) == [HEAD] and (result["reused"], result["embedded"]) == (23, 1)


def test_destination_failure_in_the_next_run_is_not_hidden_by_the_previous_refusal(many):
    _build_with_refused_head(many)
    published = many.env.es["B"].pub_name
    many.on_head, many.fail = lambda: None, HEAD

    assert _build(many.slot)["error"] == "embedding_incomplete"
    assert HEAD in many.bodies and many.env.es["B"].pub_name == published


def test_same_run_does_not_send_the_refused_text_again(many, run):
    run.id = 1
    _build_with_refused_head(many)

    result = _build(many.slot)

    assert result.get("error") is None and result["vectors_missing"] == 1
    assert HEAD not in many.bodies


@pytest.fixture
def entries(monkeypatch):
    """処理の入口ごとの呼び出し。入口が記録を片付けた後に、隔離の記録が残っているかを返す。"""
    seen: list = []

    def note(result):
        def stub(*a, **k):
            seen.append(embed_fill.any_isolated("w"))
            return result
        return stub

    def early():
        ahead = embed_early.EarlyEmbed("w")
        try:
            ahead._open()
            assert ahead.run is not None
            seen.append(embed_fill.any_isolated("w"))
        finally:
            ahead.close()

    class Reached(Exception):
        pass

    def guard(world):
        seen.append(embed_fill.any_isolated(world))
        raise Reached

    def fill():
        with monkeypatch.context() as m:
            m.setattr(embed_fill, "_EmbedGuard", guard)
            with pytest.raises(Reached):
                missing_vectors.fill_missing_vectors("w", ingest_no=1)

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(build, "_index_world", note(({"error": "stub"}, None)))
    monkeypatch.setattr(partial, "_attempt", note((partial._Decision(mode="partial"), {"error": "embedding_incomplete"})))
    monkeypatch.setattr(doc_replace, "_prepare", note((None, None, None, {"error": "stub"})))
    monkeypatch.setattr(embed_early.es_publish, "RebuildEstimate", lambda *a, **k: SimpleNamespace(manifest={}))
    monkeypatch.setattr(embed_early.es_publish, "resolve_embed_target", lambda *a: (EC, None, False))
    monkeypatch.setattr(embed_early.es_publish, "embed_feature_matches", lambda *a: True)
    monkeypatch.setattr(embed_early.embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(embed_early.embedding_choice, "fill_only", lambda: False)
    monkeypatch.setattr(embed_early.base, "available", lambda: True)
    monkeypatch.setattr(embed_early.base, "_settings", lambda settings: {})
    monkeypatch.setattr(embed_early.base, "_embed_system_settings_snapshot", lambda: {})
    monkeypatch.setattr(embed_early.embeddings, "cfg", lambda *a, **k: EC)
    monkeypatch.setattr(embed_early.embed_cache, "_switch_pending", lambda world: False)
    monkeypatch.setattr(embed_early.indices, "_index_meta_read", lambda world: (None, False))
    monkeypatch.setattr(embed_early.indices, "_index_meta", lambda world: {"ingest_no": 1, "dim": 4})
    monkeypatch.setattr(embed_early.recovery_context, "active", lambda ec: False)
    monkeypatch.setattr(missing_vectors, "count_missing_vectors", lambda world: 1)

    calls = {
        "rebuild": lambda: build.build_index("w", row=None),
        "update": lambda: partial.build_world("w", content_sig="sig", row=None),
        "replace": lambda: doc_replace.replace_documents("w", [], row=None, content_sig="sig"),
        "early": early,
        "fill": fill,
        "rebuild_after_early": lambda: build.build_index("w", row=None, early=build._EmbedRun(EC)),
        "update_after_early": lambda: partial.build_world("w", content_sig="sig", row=None, early=build._EmbedRun(EC)),
    }

    def enter(name):
        calls[name]()
        return seen.pop()

    return enter


@pytest.mark.parametrize("entry", ["rebuild", "update", "replace", "early", "fill"])
def test_every_entry_forgets_other_runs_and_keeps_its_own(entries, run, entry):
    embed_fill._mark_isolated("w", EC, ["bad"])
    assert entries(entry) is False   # 取り込みの外では、呼び出しごとに別の実行

    run.id = 1
    embed_fill.begin_run("w")
    embed_fill._mark_isolated("w", EC, ["bad"])
    embed_fill._mark_isolated("other", EC, ["bad"])
    assert entries(entry) is True

    run.id = 2
    assert entries(entry) is False
    assert embed_fill.any_isolated("other")   # ほかの資料フォルダの記録には触れない


@pytest.mark.parametrize("run_id", [None, 1])
@pytest.mark.parametrize("entry", ["rebuild_after_early", "update_after_early"])
def test_refusals_found_while_sending_early_are_inherited(entries, run, entry, run_id):
    run.id = run_id
    embed_fill.begin_run("w")
    embed_fill._mark_isolated("w", EC, ["bad"])

    assert entries(entry) is True
