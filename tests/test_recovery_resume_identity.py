"""上限で止まった Infinity の復旧ジョブを、自動再開・手動の「更新」がどの識別子と宛先で引き継ぐか。

受付のルート・起動時の再開・依頼の受付・識別子の決定・送信の門番は実物を通す。DB（取り込みの記録と復旧の状態）と、設定の読み直し・登録と鍵の照会だけをメモリに置き換える。
"""
from __future__ import annotations

import contextlib
import copy
import json
import time
from types import SimpleNamespace

import pytest

from sherpa import app_version, infinity_checks, infinity_keys, infinity_recovery, llm_hosts, recovery_store, store
from sherpa import infinity_recovery_policy as policy
from sherpa.embed_request import EmbedFailure
from sherpa.ingest import background, recovery_context, resume
from sherpa.publication import updates
from sherpa.routers.world_admin import change, dispatch, status

WORLD = "w1"
INFINITY = {"provider": "infinity", "url": "http://infinity-a.example:7997", "model": "model-a", "dim": 256}
OUTAGE = EmbedFailure("http", status=503, error_type="HTTPError")


class Ledger:
    """`ingest_runs`・`recovery_jobs` と、読み直したときの設定の代わり。"""

    def __init__(self):
        self.rows: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self.configured: dict | None = dict(INFINITY)
        self.system: dict | None = {"registered": True, "embed": True, "key": True}

    def require_registered(self, system, url):
        if not system["registered"]:
            raise llm_hosts.PreflightRejected(f"未登録: {url}")

    def endpoint(self, system, url):
        if not system["key"]:
            raise LookupError(f"鍵がありません: {url}")

    def enqueue(self, world, op, payload, fingerprint, version, *, keys=(), created_by="admin", progress=None):
        active = next((r for r in self.rows if r["status"] in ("queued", "extracting")), None)
        if active is not None:
            same = (active["op"], active["fingerprint"]) == (op, fingerprint)
            return ("joined" if same else "conflict"), active
        row = {"id": len(self.rows) + 1, "version": world, "status": "queued", "op": op, "payload": payload,
               "fingerprint": fingerprint, "extraction_snapshot": None}
        self.rows.append(row)
        return "created", row

    def runs(self, world, limit=50):
        return copy.deepcopy([r for r in reversed(self.rows) if r["version"] == world][:limit])

    def interrupted_latest(self):
        row = self.rows[-1]
        snap = row["extraction_snapshot"] or {}
        if row["status"] != "failed" or snap.get("interrupted") is not True:
            return []
        return [{"world_id": row["version"], "run_id": row["id"], "op": snap["op"], "payload": row["payload"],
                 "stop_reason": snap.get("stop_reason")}]

    def claim(self) -> int:
        """ワーカーが依頼を拾ったところまで（`claim_queued_run` と `run_claimed` の始め）。"""
        row = self.rows[-1]
        assert row["status"] == "queued"
        row.update(status="extracting", extraction_snapshot={"op": row["op"]})
        background.bind_run(row["id"])
        return row["id"]

    def interrupt(self, **extra):
        self.rows[-1]["status"] = "failed"
        self.rows[-1]["extraction_snapshot"].update(interrupted=True, **extra)
        background.unbind_run()

    def finish(self, status_name="auto_published_with_flags"):
        self.rows[-1].update(status=status_name, extraction_snapshot={"flags": []})
        background.unbind_run()

    @contextlib.contextmanager
    def locked(self, job):
        yield

    def load(self, job):
        return copy.deepcopy(self.jobs.get(job, {}))

    def save(self, job, data):
        self.jobs[job] = json.loads(json.dumps(data))


@pytest.fixture
def ledger(monkeypatch):
    made = Ledger()
    monkeypatch.setenv("SHERPA_RESUME_INTERRUPTED", "1")
    monkeypatch.setattr(background, "_accepting", True)
    monkeypatch.setattr(app_version, "current", lambda: "test")
    monkeypatch.setattr(updates, "check", lambda *args, **kwargs: None)
    monkeypatch.setattr(store, "enqueue_ingest_run", made.enqueue)
    monkeypatch.setattr(store, "list_ingest_runs", made.runs)
    monkeypatch.setattr(store, "list_worlds_with_interrupted_latest_run", made.interrupted_latest)
    monkeypatch.setattr(store, "get_world", lambda wid: {"root_path": "/unused"})
    for module in (recovery_store, infinity_recovery):
        for name in ("locked", "load", "save"):
            monkeypatch.setattr(module, name, getattr(made, name))
    monkeypatch.setattr(infinity_recovery.probe, "check", lambda c: pytest.fail("上限の後に確認してはいけない"))
    monkeypatch.setattr(infinity_recovery.probe, "embed_config", SimpleNamespace(cfg=lambda **kwargs: made.configured))
    monkeypatch.setattr(infinity_checks, "fresh_settings", lambda **kwargs: made.system)
    monkeypatch.setattr(infinity_checks, "require_registered", made.require_registered)
    monkeypatch.setattr(infinity_checks, "_registered", lambda system, purpose, url, model: system[purpose])
    monkeypatch.setattr(infinity_keys, "endpoint", made.endpoint)
    monkeypatch.setattr(change.base, "_current_user", lambda request: {"uid": "admin"})
    monkeypatch.setattr(change.base, "_require_admin", lambda user: user)
    monkeypatch.setattr(change.disk_estimate, "log_start", lambda *args, **kwargs: None)
    monkeypatch.setattr(dispatch.run_summary, "_run_state_forget", lambda wid: None)
    monkeypatch.setattr(status, "_recovery_jobs", {})
    try:
        yield made
    finally:
        background.unbind_run()


def _update() -> dict:
    return change.world_refresh(WORLD, None)


def _exhaust(ledger: Ledger, job: str) -> None:
    """自動の再開の回数を使い切った状態にする。"""
    data = policy.begin({**ledger.jobs[job], "resumes": policy.MAX_RESUMES}, OUTAGE, time.time())
    assert (data["state"], data["limit"]) == (policy.MANUAL, "resumes")
    ledger.save(job, data)


def _started(ledger: Ledger) -> dict:
    """「更新」で始めた取り込みが、Infinity へ送る直前まで進んだところ。"""
    assert _update()["joined"] is False
    ledger.claim()
    return recovery_context.attach(WORLD, dict(INFINITY))


def _may_send(ec: dict) -> bool:
    return policy.is_open(infinity_recovery._enter(ec[recovery_context.KEY], ec))


def test_automatic_resume_keeps_the_job_and_its_limit(ledger):
    assert _started(ledger)[recovery_context.KEY] == "ingest:1"
    _exhaust(ledger, "ingest:1")
    for run_id in (2, 3):   # 何度起動し直しても、最初の番号のまま
        ledger.interrupt()
        assert resume.resume_interrupted() == [WORLD]
        assert ledger.claim() == run_id
        ec = recovery_context.attach(WORLD, dict(INFINITY))
        assert ec[recovery_context.KEY] == "ingest:1"
        assert not _may_send(ec)
        assert status._recovery_job(WORLD, run_id) == "ingest:1"
    assert ledger.jobs["ingest:1"]["limit"] == "resumes"
    assert set(ledger.jobs) == {"ingest:1"}


@pytest.mark.parametrize("stop", [{}, {"stop_reason": background.LOW_DISK_STOP_REASON}])
def test_manual_update_right_after_an_interruption_continues_the_job(ledger, stop):
    _started(ledger)
    _exhaust(ledger, "ingest:1")
    ledger.interrupt(**stop)
    ec = _started(ledger)
    assert ec[recovery_context.KEY] == "ingest:1"
    assert not _may_send(ec)


@pytest.mark.parametrize("ended", ["auto_published_with_flags", "failed"])
def test_manual_update_after_a_finished_run_is_independent(ledger, ended):
    _started(ledger)
    _exhaust(ledger, "ingest:1")
    ledger.finish(ended)
    assert resume.resume_interrupted() == []   # 上限で終わった回は中断ではない
    ec = _started(ledger)
    assert ec[recovery_context.KEY] == "ingest:2"
    assert _may_send(ec)
    assert ledger.jobs["ingest:1"]["state"] == policy.MANUAL


@pytest.mark.parametrize("changed", [
    {"url": "http://infinity-b.example:7997"}, {"model": "model-b"},
    {"dim": 128}, {"requested_dim": 128, "dim": 128}, {"requested_dim": 256},
    {"provider": "openai", "url": "https://cloud.example/v1", "model": "model-c"}])
def test_resume_does_not_send_to_another_target(ledger, changed):
    _started(ledger)
    infinity_recovery._report("ingest:1", 0, OUTAGE)   # 障害の記録の後でも、控えた宛先と照合できる
    before = ledger.load("ingest:1")
    assert before["total_checks"] == 1
    ledger.interrupt()
    assert resume.resume_interrupted() == [WORLD]
    ledger.claim()
    now = {**INFINITY, **changed}
    with pytest.raises(recovery_context.RecoveryTargetChanged) as error:
        recovery_context.attach(WORLD, dict(now))
    assert "example" not in str(error.value)
    assert ledger.jobs == {"ingest:1": before}

    # 止めた回は中断ではないので自動では続かず、次の「更新」は今の設定で独立に始まる
    ledger.finish()
    assert resume.resume_interrupted() == []
    assert _update()["joined"] is False
    ledger.claim()
    ec = recovery_context.attach(WORLD, dict(now))
    if now["provider"] == "infinity":
        assert ec[recovery_context.KEY] == "ingest:3"
        assert _may_send(ec)
    else:
        assert ec == now


@pytest.mark.parametrize("system", [
    None, {"registered": False}, {"embed": False}, {"key": False}])
def test_resume_without_permission_stops_before_the_gate_and_keeps_the_budget(ledger, system):
    _started(ledger)
    infinity_recovery._report("ingest:1", 0, OUTAGE)
    before = ledger.load("ingest:1")
    ledger.interrupt()
    assert resume.resume_interrupted() == [WORLD]
    ledger.claim()
    ledger.system = None if system is None else {**ledger.system, **system}
    with pytest.raises(recovery_context.RecoveryTargetChanged) as error:
        recovery_context.attach(WORLD, dict(INFINITY))
    assert "example" not in str(error.value)
    assert ledger.jobs == {"ingest:1": before}


@pytest.mark.parametrize("configured", [
    None, {**INFINITY, "model": "model-b"}, {**INFINITY, "requested_dim": 256}, {**INFINITY, "dim": 128}])
def test_resume_stops_when_the_reread_settings_differ(ledger, configured):
    """渡された設定が始めたときと同じでも、読み直した設定が違えば送らない。"""
    _started(ledger)
    infinity_recovery._report("ingest:1", 0, OUTAGE)
    before = ledger.load("ingest:1")
    ledger.interrupt()
    assert resume.resume_interrupted() == [WORLD]
    ledger.claim()
    ledger.configured = configured
    with pytest.raises(recovery_context.RecoveryTargetChanged):
        recovery_context.attach(WORLD, dict(INFINITY))
    assert ledger.jobs == {"ingest:1": before}


def test_saved_target_survives_every_policy_transition(ledger):
    _started(ledger)
    pinned, now = ledger.load("ingest:1"), time.time()
    assert set(pinned) == {"target", "target_dim"}
    waiting = policy.begin(pinned, OUTAGE, now)
    claimed = policy.claim(waiting, "token", now)
    manual = policy.begin({**pinned, "resumes": policy.MAX_RESUMES}, OUTAGE, now)
    expired = policy.refresh(waiting, now + policy.MAX_ELAPSED_SECONDS + policy.LONGEST_WAIT)
    assert (manual["state"], expired["state"]) == (policy.MANUAL, policy.MANUAL)
    for data in (waiting, claimed, manual, expired, policy.release(claimed), policy.reserve(claimed, now),
                 policy.allow_manual_check(manual, now), policy.settle(claimed, "ok", None, now),
                 policy.settle(claimed, "transient", "timeout", now), policy.settle(claimed, "fatal", "http_401", now)):
        assert {key: data.get(key) for key in pinned} == pinned


def test_saved_target_does_not_reveal_the_address_or_look_like_an_outage(ledger):
    _started(ledger)
    saved = ledger.jobs["ingest:1"]
    assert "infinity-a" not in json.dumps(saved) and "model-a" not in json.dumps(saved)
    assert infinity_recovery.status("ingest:1") == {}
    recovery_context.attach(WORLD, dict(INFINITY))   # 同じ回の後の段は、同じ控えで通る
    assert ledger.jobs["ingest:1"] == saved


def test_interrupted_fill_waits_for_a_person(ledger):
    change.world_refresh(WORLD, None, embedding="fill", confirm_cost=True)
    ledger.claim()
    recovery_context.attach(WORLD, dict(INFINITY))
    ledger.interrupt()
    assert resume.resume_interrupted() == []


def test_unknown_run_is_refused_only_for_infinity(ledger):
    background.bind_run(99)
    with pytest.raises(LookupError):
        recovery_context.attach(WORLD, dict(INFINITY))
    other = {**INFINITY, "provider": "ollama"}
    assert recovery_context.attach(WORLD, other) is other
    assert ledger.jobs == {}
