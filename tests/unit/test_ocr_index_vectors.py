"""`es.ocr_index_vectors`: 送信の許可・延期・Infinity の復旧待ちと、ベクトルの欠けの扱い。"""
from __future__ import annotations

import sys
import time
from array import array
from types import SimpleNamespace

import pytest

import sherpa
from sherpa import embedding_choice, embeddings
from sherpa.es import base, embed_fill, embed_keep, ocr_index_vectors
from sherpa.es.ocr_index_guard import Halt
from sherpa.ingest import background

JOB = "ocr:" + "a" * 64
OLLAMA = {"provider": "ollama", "url": "http://localhost:1", "model": "m", "dim": 3}
INFINITY = {**OLLAMA, "provider": "infinity"}


@pytest.fixture
def env(monkeypatch):
    env = SimpleNamespace(calls=[], deferred=False, vector=array("b", [1, 2, 3]), status={}, rechecks=0, run_id=None)
    monkeypatch.setattr(embed_fill, "_isolated_at", {})
    monkeypatch.setattr(embed_fill, "_isolated_run", {})
    monkeypatch.setattr(background, "active_run_id", lambda: env.run_id)

    def fill(_world, texts, ec, _guard=None, **_kw):
        env.calls.append((list(texts), ec, embedding_choice.deferred()))
        return [env.vector] * len(texts), 0, len(texts)

    recovery = SimpleNamespace(status=lambda job: env.status if job == JOB else pytest.fail("別の仕事を照会した"))
    monkeypatch.setitem(sys.modules, "sherpa.infinity_recovery", recovery)
    monkeypatch.setattr(sherpa, "infinity_recovery", recovery, raising=False)
    monkeypatch.setattr(embed_fill, "_embed_fill", fill)
    monkeypatch.setattr(ocr_index_vectors, "_deferred_by_admin", lambda _world: env.deferred)
    return env


def _embed(env, ec, texts=("a", "b")):
    def recheck():
        env.rechecks += 1

    return ocr_index_vectors.embed("w1", list(texts), ec, job=JOB, recheck=recheck)


def _halt(env, ec):
    with pytest.raises(Halt) as caught:
        _embed(env, ec)
    return caught.value.state, caught.value.reason


def test_recheck_runs_before_every_batch(env, monkeypatch):
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 2)
    assert len(_embed(env, OLLAMA, "abcde")) == 5
    assert [len(texts) for texts, _ec, _deferred in env.calls] == [2, 2, 1]
    assert env.rechecks == 3
    assert "_recovery_job" not in OLLAMA


def test_admin_deferral_uses_saved_vectors_only(env):
    env.deferred = True
    _embed(env, OLLAMA)
    assert [deferred for _texts, _ec, deferred in env.calls] == [True]
    env.vector = None
    assert _halt(env, OLLAMA) == ("held", "embedding_deferred")
    assert not embedding_choice.deferred()


def test_run_deferral_is_respected(env):
    env.vector = None
    with embedding_choice.selected("defer"):
        assert _halt(env, OLLAMA) == ("held", "embedding_deferred")


def _admin_answers(monkeypatch, *answers):
    """延期の照会に順に答える（最初の 1 回はまとまりの前、以後はまとまりごと）。例外なら投げる。"""
    left = list(answers)

    def ask(_world):
        assert left, "延期を余計に照会した"
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(ocr_index_vectors, "_deferred_by_admin", ask)
    return left


def test_deferral_during_processing_stops_later_batches(env, monkeypatch):
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 2)
    left = _admin_answers(monkeypatch, False, False, True)
    assert len(_embed(env, OLLAMA, "abcde")) == 5
    assert [deferred for _texts, _ec, deferred in env.calls] == [False, True, True]
    assert env.rechecks == 3
    assert not left
    assert not embedding_choice.deferred()


def test_deferral_during_processing_reports_missing_vectors(env, monkeypatch):
    def fill(_world, texts, ec, _guard=None, **_kw):
        deferred = embedding_choice.deferred()
        env.calls.append((list(texts), ec, deferred))
        return [None if deferred else env.vector] * len(texts), 0, 0

    monkeypatch.setattr(embed_fill, "_embed_fill", fill)
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 1)
    _admin_answers(monkeypatch, False, False, True)
    assert _halt(env, OLLAMA) == ("held", "embedding_deferred")
    assert [(texts, deferred) for texts, _ec, deferred in env.calls] == [(["a"], False), (["b"], True)]


def test_deferral_during_processing_does_not_wait_for_infinity(env, monkeypatch):
    env.status = {"state": "manual"}
    _admin_answers(monkeypatch, False, True)
    assert len(_embed(env, INFINITY)) == 2
    assert [deferred for _texts, _ec, deferred in env.calls] == [True]


@pytest.mark.parametrize("answers, sent", [((), []), ((False,), []), ((False, False), [["a"]])])
def test_unreadable_deferral_stops_before_sending(env, monkeypatch, answers, sent):
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", 1)
    left = _admin_answers(monkeypatch, *answers, RuntimeError("db"))
    assert _halt(env, OLLAMA) == ("held", "embedding_choice_unavailable")
    assert [texts for texts, _ec, _deferred in env.calls] == sent
    assert not left


@pytest.mark.parametrize("status, expected", [
    ({"state": "manual"}, ("held", "infinity_manual")),
    ({"state": "failed"}, ("failed", "infinity_failed")),
    ({"state": "waiting", "next_at": time.time() + 3600}, ("held", "infinity_waiting")),
])
def test_infinity_is_not_called_while_unavailable(env, status, expected):
    env.status = status
    assert _halt(env, INFINITY) == expected
    assert not env.calls


@pytest.mark.parametrize("status", [{}, {"state": "recovered"}, {"state": "waiting", "next_at": 1}])
def test_infinity_is_called_when_due(env, status):
    env.status = status
    assert len(_embed(env, INFINITY)) == 2


def test_infinity_failure_reports_waiting(env):
    env.vector, env.status = None, {"state": "waiting", "next_at": 1}
    assert _halt(env, INFINITY) == ("held", "infinity_waiting")


def test_other_providers_do_not_read_infinity_status(env):
    env.status = {"state": "manual"}
    assert len(_embed(env, OLLAMA)) == 2


@pytest.mark.parametrize("vector", [None, array("b", [0, 0, 0])])
def test_unusable_vector_is_never_passed_on(env, vector):
    env.vector = vector
    assert _halt(env, OLLAMA) == ("held", "embedding_incomplete")


def test_model_mismatch_needs_attention(env, monkeypatch):
    def mismatch(*_a, **_kw):
        raise embed_keep.EmbedModelMismatch("w1")

    monkeypatch.setattr(embed_fill, "_embed_fill", mismatch)
    assert _halt(env, OLLAMA) == ("failed", "embed_model_mismatch")


@pytest.fixture
def refusing(env, monkeypatch):
    """`texts` の文だけを拒む接続先。本物の `_embed_fill` と同じく、隔離の記録がある文は送らない。`sent` は呼び出しごとに送った文。"""
    state = SimpleNamespace(texts={"a"}, sent=[])

    def fill(world, texts, ec, _guard=None, **_kw):
        send = [t for t in texts if not embed_fill.is_isolated(world, ec, t)]
        state.sent.append(send)
        if refused := [t for t in send if t in state.texts]:
            embed_fill._mark_isolated(world, ec, refused)
        vectors = [None if embed_fill.is_isolated(world, ec, t) else env.vector for t in texts]
        return vectors, 0, len(send) - len(refused)

    monkeypatch.setattr(embed_fill, "_embed_fill", fill)
    return state


@pytest.mark.parametrize("first, second", [(None, None), (1, 2), (1, None)])
def test_refusal_in_an_earlier_run_is_sent_again(env, refusing, first, second):
    embed_fill._mark_isolated("other", OLLAMA, ["a"])
    env.run_id = first
    assert _halt(env, OLLAMA) == ("held", "embedding_incomplete")

    refusing.texts, env.run_id = set(), second
    assert _embed(env, OLLAMA) == [env.vector, env.vector]
    assert refusing.sent == [["a", "b"], ["a", "b"]]
    assert embed_fill.any_isolated("other")   # ほかの資料フォルダの記録には触れない


def test_refusal_in_the_same_run_is_not_sent_again(env, refusing):
    env.run_id = 1
    assert _halt(env, OLLAMA) == ("held", "embedding_incomplete")
    assert _halt(env, OLLAMA) == ("held", "embedding_incomplete")
    assert refusing.sent == [["a", "b"], ["b"]]


@pytest.mark.parametrize("ec, deferred, texts", [(OLLAMA, True, "ab"), (OLLAMA, False, ""), (None, False, "ab")])
def test_refusals_are_kept_when_nothing_is_sent(env, ec, deferred, texts):
    embed_fill._mark_isolated("w1", OLLAMA, ["a"])
    env.deferred = deferred
    _embed(env, ec, texts)
    assert embed_fill.is_isolated("w1", OLLAMA, "a")


def _destination(monkeypatch, ec, *, unavailable=False):
    seen = {}

    def cfg(_settings, **kw):
        seen.update(kw)
        return ec

    monkeypatch.setattr(base, "_settings", lambda _s: {})
    monkeypatch.setattr(base, "_embed_system_settings_snapshot", dict)
    monkeypatch.setattr(embeddings, "cfg", cfg)
    monkeypatch.setattr(embeddings, "cloud_selected_but_unavailable", lambda **_kw: unavailable)
    return seen


def test_destination_never_probes_the_network(monkeypatch):
    seen = _destination(monkeypatch, None)
    assert ocr_index_vectors.destination({}) is None
    assert seen["probe"] is False


@pytest.mark.parametrize("ec, unavailable, meta, reason", [
    (None, True, {"embed_provider": "infinity", "dim": 3}, "embedding_cloud_unavailable"),
    (None, False, {"embed_provider": "ollama", "dim": 3}, "embed_config_changed"),
    (OLLAMA, False, {}, "embed_config_changed"),
])
def test_unusable_destination_is_not_downgraded_to_text_only(monkeypatch, ec, unavailable, meta, reason):
    _destination(monkeypatch, ec, unavailable=unavailable)
    with pytest.raises(Halt) as caught:
        ocr_index_vectors.destination(meta)
    assert (caught.value.state, caught.value.reason) == ("held", reason)
