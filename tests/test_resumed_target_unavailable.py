"""Infinity を使う取り込みで、送り先か次元を決められないとき、本文検索だけの索引を作らずに止める。
次元を測る送信も、宛先を照合してから、同じジョブの復旧の待ちと上限に従う。

接続先の解決・ジョブの識別子・宛先の控え・復旧の待ちと上限は実物を通す。DB・公開版の設定・Infinity への送信・停止要求の監視・時計だけを置き換える。
"""
from __future__ import annotations

import contextlib
import math
from array import array

import pytest

from sherpa import (embed_config, embed_infinity, embed_request, embedding_choice, es_publish, infinity_checks, infinity_keys,
                    infinity_recovery, llm_hosts, recovery_store, store)
from sherpa import infinity_recovery_policy as policy
from sherpa.es import base, build, checkpoints
from sherpa.infinity_recovery_probe import PROBE_TEXT
from sherpa.ingest import background, recovery_context, resume
from sherpa.publication import binding, models

WORLD = "w1"
JOB = "ingest:1"
URL = "http://infinity-a.example:7997"
OLLAMA_URL = "http://127.0.0.1:11434"
OP = min(resume.RESUMABLE_OPS - {"delete"})
DIM_TEXT = "dimension probe"
DOWN = math.inf


class State:
    def __init__(self):
        self.rows: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self.settings: dict = {}
        self.system: dict | None = {}
        self.dim = 256
        self.outages: float = 0   # この回数だけ、送信を一時的な障害にする
        self.rejected = False
        self.sent: list[str] = []
        self.unmanaged = 0   # ジョブの上限の外で次元を測ろうとした回数
        self.watching = False
        self.stop_at = DOWN
        self.clock = 1_000_000.0

    def use(self, kind: str) -> None:
        """今の設定を選ぶ。"""
        self.settings = {
            "infinity": {"provider": "infinity", "model": "model-a", "url": URL, "target": models._target({}, URL)},
            "infinity-b": {"provider": "infinity", "model": "model-b", "url": URL, "target": models._target({}, URL)},
            "ollama": {"provider": "ollama", "model": "model-o", "url": OLLAMA_URL, "target": models._target({}, OLLAMA_URL)},
            "none": {"provider": None, "model": None, "url": None},
        }[kind]

    def start(self) -> None:
        self.rows.append({"id": len(self.rows) + 1, "status": "extracting", "extraction_snapshot": {"op": OP}})
        background.bind_run(self.rows[-1]["id"])

    def interrupt(self) -> None:
        self.rows[-1].update(status="failed", extraction_snapshot={"op": OP, "interrupted": True})
        background.unbind_run()

    def resolve(self):
        return es_publish.resolve_embed_target(WORLD, {}, {})

    def pin(self) -> None:
        """Infinity へ資料を送る直前まで進め、宛先を控えさせる。"""
        self.use("infinity")
        ec, abort, _keep = self.resolve()
        assert (ec["provider"], ec["dim"], abort) == ("infinity", 256, False)
        recovery_context.attach(WORLD, ec)
        assert set(self.jobs) == {f"ingest:{self.rows[-1]['id']}"}
        self.sent.clear()

    def send(self, texts, c, timeout):
        assert self.watching, "停止要求を確かめられない送信"
        assert self.jobs[c[recovery_context.KEY]]["target"] == recovery_context._target_hash(c), "宛先を照合する前の送信"
        self.sent.extend(texts)
        if self.rejected:
            raise llm_hosts.PreflightRejected("拒否")
        if self.outages:
            self.outages -= 1
            raise ConnectionError()
        return [array("f", [1.0]) * self.dim for _ in texts]

    def measure_unmanaged(self, *args, **kwargs):
        self.unmanaged += 1

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    @contextlib.contextmanager
    def watch(self, ec):
        assert recovery_context.active(ec)

        def check() -> None:
            if self.clock >= self.stop_at:
                raise embed_request.SendCancelled

        token = embed_request._send_check.set(check)
        self.watching = True
        try:
            yield
        finally:
            self.watching = False
            embed_request._send_check.reset(token)


@pytest.fixture
def state(monkeypatch):
    made = State()

    @contextlib.contextmanager
    def locked(job):
        yield

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(store, "list_ingest_runs", lambda world, limit=50: list(reversed(made.rows))[:limit])
    for module in (recovery_store, infinity_recovery):
        monkeypatch.setattr(module, "locked", locked)
        monkeypatch.setattr(module, "load", lambda job: dict(made.jobs.get(job, {})))
        monkeypatch.setattr(module, "save", made.jobs.__setitem__)
    monkeypatch.setattr(infinity_recovery, "_now", lambda: made.clock)
    monkeypatch.setattr(infinity_recovery, "_monotonic", lambda: made.clock)
    monkeypatch.setattr(infinity_recovery, "_sleep", made.sleep)
    monkeypatch.setattr(checkpoints, "watch_recovery", made.watch)
    monkeypatch.setattr(binding, "current", lambda: {"settings": made.settings})
    monkeypatch.setattr(infinity_checks, "fresh_settings", lambda **kwargs: made.system)
    monkeypatch.setattr(infinity_keys, "endpoint", lambda *args: None)
    monkeypatch.setattr(embed_infinity, "require_allowed", lambda *args: None)
    monkeypatch.setattr(embed_infinity, "dimension", made.measure_unmanaged)
    monkeypatch.setattr(embed_infinity, "send", made.send)
    monkeypatch.setattr(embed_config, "ollama_embed_dim", lambda *args, **kwargs: None)
    monkeypatch.setattr(es_publish, "index_has_vectors", lambda world: False)
    try:
        yield made
    finally:
        background.unbind_run()


def _resumed(state: State, kind: str, *, pinned: bool) -> None:
    """1 回目を中断し、続きの run を始めたときの設定を `kind`（次元は測れない）にする。"""
    state.start()
    if pinned:
        state.pin()
    state.interrupt()
    state.start()
    state.use(kind)
    state.outages = DOWN


def test_first_run_waits_for_recovery_and_continues(state):
    state.start()
    state.use("infinity")
    state.outages = 3
    ec, abort, keep = state.resolve()
    assert (ec["dim"], abort, keep) == (256, False, False)
    assert not recovery_context.active(ec)
    assert state.sent == [DIM_TEXT, PROBE_TEXT, PROBE_TEXT, PROBE_TEXT, DIM_TEXT]
    assert state.unmanaged == 0
    assert (state.jobs[JOB]["state"], state.jobs[JOB]["resumes"]) == (policy.RECOVERED, 1)


def test_first_run_stops_at_the_job_limit_without_waiting_again(state):
    state.start()
    state.use("infinity")
    state.outages = DOWN
    assert state.resolve() == (None, True, True)
    assert (state.jobs[JOB]["state"], state.jobs[JOB]["limit"]) == (policy.MANUAL, "consecutive")
    assert len(state.sent) == 1 + policy.MAX_CONSECUTIVE
    assert state.unmanaged == 0

    sent, clock = list(state.sent), state.clock
    assert state.resolve() == (None, True, True)
    assert (state.sent, state.clock) == (sent, clock)


def test_first_run_stops_at_once_when_waiting_cannot_help(state):
    state.start()
    state.use("infinity")
    state.rejected = True
    clock = state.clock
    assert state.resolve() == (None, True, True)
    assert (state.sent, state.clock) == ([DIM_TEXT], clock)
    assert "state" not in state.jobs[JOB]


def test_stop_request_ends_the_wait(state):
    state.start()
    state.use("infinity")
    state.outages = DOWN
    state.stop_at = state.clock + 5
    with pytest.raises(embed_request.SendCancelled):
        state.resolve()
    assert state.sent == [DIM_TEXT]
    assert state.clock == state.stop_at


def test_resume_does_not_probe_another_target(state):
    _resumed(state, "infinity-b", pinned=True)
    before = dict(state.jobs)
    with pytest.raises(recovery_context.RecoveryTargetChanged):
        state.resolve()
    assert (state.sent, state.jobs) == ([], before)


def test_resume_does_not_probe_without_permission(state):
    _resumed(state, "infinity", pinned=True)
    before = dict(state.jobs)
    state.system = None
    with pytest.raises(recovery_context.RecoveryTargetChanged):
        state.resolve()
    assert (state.sent, state.jobs) == ([], before)


def test_dimension_measured_after_pinning_is_still_compared_on_resume(state):
    state.start()
    state.use("infinity")
    ec, _abort, _keep = state.resolve()
    assert state.jobs[JOB]["target_dim"] is None
    recovery_context.attach(WORLD, ec)
    assert state.jobs[JOB]["target_dim"] == 256
    state.interrupt()
    state.start()
    state.dim = 128
    ec, abort, _keep = state.resolve()
    assert (ec["dim"], abort) == (128, False)
    with pytest.raises(recovery_context.RecoveryTargetChanged):
        recovery_context.attach(WORLD, ec)
    assert state.jobs[JOB]["target_dim"] == 256


def test_resume_of_an_infinity_job_stops_at_the_same_job_limit(state):
    _resumed(state, "infinity", pinned=True)
    pinned = dict(state.jobs[JOB])
    assert state.resolve() == (None, True, True)
    assert set(state.jobs) == {JOB}
    assert state.jobs[JOB]["state"] == policy.MANUAL
    assert {key: state.jobs[JOB][key] for key in pinned} == pinned


@pytest.mark.parametrize("kind", ["none", "ollama"])
def test_resume_of_an_infinity_job_stops_without_a_usable_target(state, kind):
    _resumed(state, kind, pinned=True)
    before = dict(state.jobs)
    ec, abort, _keep = state.resolve()
    assert (ec, abort) == (None, True)
    assert (state.sent, state.jobs) == ([], before)


def test_resume_interrupted_before_pinning_stops_when_infinity_is_configured(state):
    _resumed(state, "infinity", pinned=False)
    assert state.resolve() == (None, True, True)
    assert set(state.jobs) == {JOB}


def test_same_run_stops_when_infinity_is_lost_after_pinning(state):
    state.start()
    state.pin()
    state.outages = DOWN
    assert state.resolve() == (None, True, True)


def test_unknown_run_stops_only_for_infinity(state):
    background.bind_run(99)
    for kind, abort in (("infinity", True), ("none", False), ("ollama", False)):
        state.use(kind)
        assert state.resolve()[1] is abort
    assert (state.sent, state.unmanaged, state.jobs) == ([], 0, {})


def _build(monkeypatch):
    monkeypatch.setattr(build.checkpoints, "_stop_point", lambda: None)
    monkeypatch.setattr(base, "available", lambda: True)
    monkeypatch.setattr(base, "_settings", lambda settings: {})
    monkeypatch.setattr(base, "_embed_system_settings_snapshot", dict)
    monkeypatch.setattr(es_publish, "check_rebuild_start", lambda *args: pytest.fail("索引の作成へ進んではいけない"))
    result, held = build._index_world(WORLD, None, None, None, None)
    assert held is None
    assert (result["error"], result["indexed"]) == ("embedding_cloud_unavailable", 0)


@pytest.mark.parametrize("kind", ["infinity", "none"])
def test_build_stops_before_touching_the_index(state, monkeypatch, kind):
    _resumed(state, kind, pinned=True)
    _build(monkeypatch)


def test_first_build_stops_before_touching_the_index(state, monkeypatch):
    state.start()
    state.use("infinity")
    state.outages = DOWN
    _build(monkeypatch)


@pytest.mark.parametrize("kind", ["none", "ollama"])
def test_resume_that_never_used_infinity_continues_with_text_search(state, kind):
    _resumed(state, kind, pinned=False)
    assert state.resolve() == (None, False, kind == "ollama")


@pytest.mark.parametrize("kind", ["none", "ollama"])
def test_first_run_without_infinity_continues_with_text_search(state, kind):
    state.start()
    state.use(kind)
    assert state.resolve() == (None, False, kind == "ollama")
    assert (state.sent, state.jobs) == ([], {})


@pytest.mark.parametrize("resumed", [False, True])
def test_explicit_deferral_is_kept(state, monkeypatch, resumed):
    if resumed:
        _resumed(state, "infinity", pinned=True)
    else:
        state.start()
        state.use("infinity")
    monkeypatch.setattr(embedding_choice, "deferred", lambda: True)
    assert state.resolve() == (None, False, True)
    assert state.sent == []


@pytest.mark.parametrize("resumed", [False, True])
def test_disabled_embedding_is_kept(state, monkeypatch, resumed):
    if resumed:
        _resumed(state, "infinity", pinned=True)
    else:
        state.start()
        state.use("infinity")
    monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    assert state.resolve() == (None, False, False)
    assert state.sent == []


def test_calls_outside_a_run_are_unchanged(state):
    state.use("infinity")
    assert state.resolve() == (None, False, True)
    assert (state.sent, state.unmanaged, state.jobs) == ([], 1, {})
