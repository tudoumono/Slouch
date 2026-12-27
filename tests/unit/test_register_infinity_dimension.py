"""新規登録の前に Infinity の次元を測る経路の選び方（`updates._measured_settings`）。通信と DB は使わない。"""
import pytest

from sherpa import embed_infinity, embed_request, embedding_choice
from sherpa.es import embed_keep
from sherpa.ingest import background, recovery_context
from sherpa.publication import binding, models, updates

WORLD = "w-register-dim"
URL = "http://infinity.test:7997"
RUN_ID = 7
DIM = 8


class Calls:
    def __init__(self):
        self.legacy = []     # 従来の確認
        self.sent = []       # 復旧のジョブで送った接続設定
        self.records = []    # 送ったときに選ばれていた公開対象
        self.checked = []    # 宛先を照合したジョブ
        self.kept = []       # 後回しの指定での次元の決定
        self.vectors = [[0.0] * DIM]


@pytest.fixture
def saved():
    return {"provider": embed_infinity.PROVIDER, "model": "m", "dimensions": None,
            "target": models._target({}, URL), "url": URL, "build": {}}


@pytest.fixture
def calls(monkeypatch, saved):
    seen = Calls()

    def legacy(url, model, **kwargs):
        seen.legacy.append((url, model))
        return DIM

    def reach(texts, config, **kwargs):
        seen.sent.append(config)
        seen.records.append(binding.current())
        return seen.vectors, None

    def initial_dimension(world, config):
        seen.kept.append(world)
        return DIM

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(models, "settings", lambda world: dict(saved))
    monkeypatch.setattr(embed_infinity, "require_allowed", lambda *args: None)
    monkeypatch.setattr(embed_infinity, "dimension", legacy)
    monkeypatch.setattr(embed_request, "reach_with_failure", reach)
    monkeypatch.setattr(embed_keep, "initial_dimension", initial_dimension)
    monkeypatch.setattr(embedding_choice, "deferred", lambda: False)
    monkeypatch.setattr(background, "active_run_id", lambda: RUN_ID)
    monkeypatch.setattr(recovery_context, "job_of", lambda world, run_id: f"ingest:{run_id}")
    monkeypatch.setattr(recovery_context, "_check_target", lambda job, ec, *, pin: seen.checked.append((job, pin)))
    return seen


def test_run_measures_with_the_recovery_job(calls, saved):
    before = binding.current()

    assert updates._measured_settings(WORLD, {}) == {**saved, "dimensions": DIM}

    assert calls.legacy == []
    assert calls.checked == [(f"ingest:{RUN_ID}", True)]
    assert [config[recovery_context.KEY] for config in calls.sent] == [f"ingest:{RUN_ID}"]
    assert calls.records[0]["settings"] == saved
    assert binding.current() == before


def test_run_refuses_when_dimension_is_unknown(calls):
    calls.vectors = None

    with pytest.raises(updates.RegisterRefused) as caught:
        updates._measured_settings(WORLD, {})

    assert caught.value.reason == "infinity_unavailable"
    assert len(calls.sent) == 1
    assert calls.legacy == []


@pytest.mark.parametrize("requested, accepted", [(DIM, True), (DIM * 2, False)])
def test_run_checks_the_requested_dimension(calls, saved, requested, accepted):
    saved["requested_dim"] = requested

    if accepted:
        assert updates._measured_settings(WORLD, {})["dimensions"] == DIM
    else:
        with pytest.raises(updates.RegisterRefused):
            updates._measured_settings(WORLD, {})

    assert calls.sent[0]["requested_dim"] == requested
    assert calls.legacy == []


def test_run_without_a_record_does_not_send(calls, monkeypatch):
    def missing(world, run_id):
        raise LookupError

    monkeypatch.setattr(recovery_context, "job_of", missing)

    with pytest.raises(updates.RegisterRefused):
        updates._measured_settings(WORLD, {})

    assert (calls.sent, calls.legacy) == ([], [])


@pytest.mark.parametrize("error", [recovery_context.RecoveryTargetChanged, embed_request.SendCancelled])
def test_interruption_is_not_turned_into_a_refusal(calls, monkeypatch, error):
    before = binding.current()

    def interrupted(world, ec):
        raise error()

    monkeypatch.setattr(recovery_context, "dimension", interrupted)

    with pytest.raises(error):
        updates._measured_settings(WORLD, {})

    assert binding.current() == before


def test_outside_a_run_keeps_the_existing_probe(calls, saved, monkeypatch):
    monkeypatch.setattr(background, "active_run_id", lambda: None)

    assert updates._measured_settings(WORLD, {}) == {**saved, "dimensions": DIM}

    assert calls.legacy == [(URL, "m")]
    assert calls.sent == []


def test_deferred_does_not_send(calls, saved, monkeypatch):
    monkeypatch.setattr(embedding_choice, "deferred", lambda: True)

    assert updates._measured_settings(WORLD, {}) == {**saved, "dimensions": DIM}

    assert calls.kept == [WORLD]
    assert (calls.sent, calls.legacy) == ([], [])


def test_other_provider_does_not_reach_the_recovery_path(calls, monkeypatch):
    monkeypatch.setattr(embed_infinity, "assignment", lambda system: None)

    assert updates._registration_settings(WORLD, {}) is None

    assert (calls.sent, calls.legacy) == ([], [])
