"""容量不足で止まった初回の取り込みを、条件を変えて再開する制御。模擬するのは DB・原本の走査・容量の見積もり・モデルへの送信だけ。"""
from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from sherpa import auth, embed_config, embeddings, scope_infer, store, webhooks, world_admin_service
from sherpa.ingest import background, jobs, recovery_context, replace_guard, resume, resume_control, resume_estimate, source_scan
from sherpa.publication import binding, models, state, updates
from sherpa.routers import ingest_messages
from sherpa.routers.world_admin import base, dispatch, resume_plan
from sherpa.routers.world_admin import models as request_models
from sherpa.store import ingest_history

WORLD = "docs"
OTHER = "other"


def _settings(**changes):
    return {"provider": "ollama", "model": "bge-m3", "dimensions": 1024, "target": "hash", "url": "http://ollama:11434",
            "build": {}, **changes}


def _state(world=WORLD, **live):
    slot = {**state.new_slot("A", _settings()), "status": "ready", **live}
    return {"world": world, "mode": "important", "live": slot, "standby": None, "busy": False, "revision": 3}


def _stopped(run_id=10, **changes):
    snapshot = {"op": "sync", "interrupted": True, "stop_reason": "low_disk",
                "capacity_stop": {"stage": "office_md", "processed": 7, "remaining": 5},
                "flags": [{"doc": None, "action": "warn", "reason": "initial_space:20:10:0:es"}]}
    return {"id": run_id, "status": "failed", "op": "register", "payload": {}, "extraction_snapshot": {**snapshot, **changes}}


class _Conn:
    """`search_publications` への読み書きだけを受ける接続。"""

    def __init__(self, env):
        self.env = env

    def transaction(self):
        return nullcontext()

    def execute(self, sql, args=()):
        row = None
        if sql.startswith("SELECT state"):
            saved = self.env.states.get(args[0])
            row = {"state": deepcopy(saved)} if saved else None
        elif sql.startswith("UPDATE public.search_publications"):
            data, world, revision = args
            if self.env.states[world]["revision"] == revision:
                self.env.states[world] = deepcopy(data.obj)
                row = {"world": world}
        elif sql.startswith("INSERT INTO public.search_publications"):
            world, data = args
            if world not in self.env.states:
                self.env.states[world] = deepcopy(data.obj)
                row = {"world": world}
        else:
            raise AssertionError(sql)
        return SimpleNamespace(fetchone=lambda: row)


class _Env:
    def __init__(self):
        self.states = {WORLD: _state(), OTHER: _state(OTHER)}
        self.row = {"world_id": WORLD, "root_path": "/src", "created_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
                    "last_sig": None, "last_synced_at": None, "last_manifest": None}
        self.runs = [_stopped()]
        self.sig, self.complete = "sig-1", True
        self.blocked, self.unknown = set(), set()
        self.answer_dim = None       # None なら求めた次元で応答する
        self.sent, self.synced = [], []
        self.selections = []         # 見積もりのたびに、絞った条件（全部なら None）
        self.sync_error = None
        self.user = {"status": "active", "role": "admin", "must_change_password": False}
        self.target_allowed = True

    def options(self, world, *, rows, dim, requested_rows=None, requested_dim=None, source=None, selected=None):
        assert binding.current(world)["slot"] == "A"
        assert source.sig == self.sig and source.complete
        self.selections.append(selected)
        pairs = [(rows, dim), *((r, d) for r in (20, 50) for d in (256, 128))]
        if requested_rows is not None:
            pairs.append((requested_rows, requested_dim))
        if selected is not None:
            pairs = [pair for pair in pairs if pair == selected]
        return [{"rows": r, "dim": d, "inputs": 9, "reused": None, "recompute": None,
                 "peak_bytes": None if (r, d) in self.unknown else 100, "final_bytes": 50, "free_bytes": 500,
                 "margin_bytes": 400, "allowed": (r, d) not in self.blocked, "warnings": []}
                for r, d in dict.fromkeys(pairs)]

    def embed(self, texts, config, **_kw):
        self.sent.append((texts, config))
        return [[1.0] * (self.answer_dim or config["dim"])]

    def cfg(self, *_args, index_dim=None, **_kw):
        saved = (binding.current() or {"settings": {}})["settings"]
        if not saved.get("provider") or not self.target_allowed:
            return None
        return {k: v for k, v in {**saved, "dim": saved.get("dimensions") or index_dim}.items() if k not in ("target", "build")}

    def history(self, world, limit, *, before=None):
        rows = sorted(self.runs, key=lambda r: -r["id"])
        return deepcopy([r for r in rows if before is None or r["id"] < before][:limit])

    def run(self, run_id):
        return next(r for r in self.runs if r["id"] == run_id)

    def start(self, change, run_id=11):
        """依頼を拾った直後の回を作り、ワーカーと同じ入口で実行する。"""
        payload = {"resume": change, "confirm_cost": True, "uid": "admin"}
        self.runs.append({"id": run_id, "status": "extracting", "op": "refresh", "payload": payload,
                          "extraction_snapshot": {"op": "refresh"}})
        jobs.run_job("refresh", WORLD, payload, run_id)

    def finish(self, _world, run_id, *, status, extraction_snapshot, **_kw):
        self.run(run_id).update(status=status, extraction_snapshot=extraction_snapshot)


@pytest.fixture
def env(monkeypatch):
    env = _Env()

    @contextmanager
    def locked(world, *, initialize=True):
        conn = _Conn(env)
        yield conn, state._read(conn, world)

    def sync(world, *, run_id, op, **_kw):
        def callback():
            env.synced.append(deepcopy(binding.current(world)))
            if env.sync_error:
                raise env.sync_error
            return {"changed": True, "status": "auto_published"}
        return updates.run(world, op, callback)

    monkeypatch.setattr(state, "locked", locked)
    monkeypatch.setattr(state, "read", lambda world: deepcopy(env.states.get(world)))
    monkeypatch.setattr(state, "requires_confirmation", lambda world: False)
    monkeypatch.setattr(state, "record_update", lambda world, **_kw: None)
    monkeypatch.setattr(binding, "exclusive", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(store, "get_world", lambda world, **_kw: dict(env.row) if env.row else None)
    monkeypatch.setattr(store, "world_lock", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(store, "_audit_insert", lambda *_a, **_kw: None)
    monkeypatch.setattr(store, "_read_system_settings_fresh", dict)
    monkeypatch.setattr(store, "get_system_settings", dict)
    monkeypatch.setattr(store, "get_user", lambda uid: dict(env.user) if env.user and uid == "admin" else None)
    monkeypatch.setattr(auth, "auth_disabled", lambda: False)
    monkeypatch.setattr(store, "update_ingest_run_snapshot",
                        lambda run_id, fields: env.run(run_id)["extraction_snapshot"].update(fields))
    monkeypatch.setattr(store, "update_ingest_run_progress", lambda *_a: None)
    monkeypatch.setattr(store, "list_ingest_runs", lambda world, limit=50: env.history(world, limit))
    monkeypatch.setattr(ingest_history, "list_recent_run_requests", env.history)
    monkeypatch.setattr(replace_guard, "finish_run", env.finish)
    monkeypatch.setattr(webhooks, "notify_run_terminal", lambda *_a, **_kw: None)
    monkeypatch.setattr(world_admin_service.change_sync, "sync", sync)
    monkeypatch.setattr(source_scan, "world_state", lambda world, **_kw: _scan(env))
    monkeypatch.setattr(resume_estimate, "options", env.options)
    monkeypatch.setattr(embed_config, "cfg", env.cfg)
    monkeypatch.setattr(embeddings, "embed", env.embed)
    return env


def _scan(env):
    result = source_scan._WorldState((env.sig, {}))
    walk = scope_infer.WalkSnapshot(Path("/src"), [], env.complete, True, root_resolved=Path("/src"))
    result.scan = source_scan._Scan(walk, [])
    return result


def _change(rows=50, dim=256):
    return {"rows": rows, "dim": dim, "token": resume_control.plan(WORLD)["token"]}


def _without_state(env, monkeypatch, *, target=True):
    """公開状態を作らない登録（既定の Ollama）。戻り値の `dim` は、今のプロセスが実測して控えた次元。"""
    del env.states[WORLD]
    measured = {"dim": None}
    monkeypatch.setattr(models, "_current", lambda world, system: _settings(dimensions=measured["dim"]))
    if target:
        env.runs[0]["extraction_snapshot"]["capacity_stop"].update(target=resume_control._target_mark(_settings()), dim=1024)
    return measured


def _refused(call, *args):
    with pytest.raises(resume_control.Refused) as caught:
        call(*args)
    return caught.value.code


# ---- 見積もりの確認 ----

def test_plan_shows_stop_and_options_without_sending(env):
    before = deepcopy(env.states)
    view = resume_control.plan(WORLD, dim=512)
    assert view["eligible"] and view["reason"] == ""
    assert (view["stage"], view["processed"], view["remaining"]) == ("office_md", 7, 5)
    assert (view["rows"], view["dim"]) == (20, 1024)
    assert [(o["rows"], o["dim"]) for o in view["options"]] == [
        (20, 1024), (20, 256), (20, 128), (50, 256), (50, 128), (20, 512)]
    assert env.sent == [] and env.states == before


def test_plan_keeps_unknown_numbers_null(env):
    env.runs = [_stopped(capacity_stop=None, stage_timings={
        "scanning": {"started_at": "2026-12-01T00:00:00"}, "es_index": {"started_at": "2026-12-01T00:05:00"}})]
    env.unknown = {(50, 256)}
    view = resume_control.plan(WORLD)
    assert (view["stage"], view["processed"], view["remaining"]) == ("es_index", None, None)
    unknown = next(o for o in view["options"] if (o["rows"], o["dim"]) == (50, 256))
    assert unknown["peak_bytes"] is None and unknown["allowed"] is False


@pytest.mark.parametrize("change", [
    lambda env: env.row.update(last_sig=""),
    lambda env: env.row.update(last_synced_at=datetime(2026, 12, 2, tzinfo=timezone.utc)),
    lambda env: env.states[WORLD]["live"].update(sig="published"),
    lambda env: env.states[WORLD].update(busy=True),
    lambda env: env.states[WORLD].update(standby=_state()["live"]),
    lambda env: env.states[WORLD].update(mode="manual"),
    lambda env: env.states[WORLD]["live"]["settings"].update(provider=None),
    lambda env: env.runs.append({**_stopped(11), "status": "queued"}),
    lambda env: env.runs.append({**_stopped(11, stop_reason=None)}),
    lambda env: env.runs.append({**_stopped(11, interrupted=False)}),
    lambda env: env.runs[0].update(payload={"embedding": "defer"}),
    lambda env: env.runs[0]["extraction_snapshot"]["capacity_stop"].update(target="別の送信先"),
    lambda env: setattr(env, "complete", False),
    lambda env: setattr(env, "sig", None),
])
def test_plan_is_limited_to_unpublished_low_disk_stop(env, change):
    change(env)
    view = resume_control.plan(WORLD)
    assert not view["eligible"] and view["reason"]
    assert view["token"] == "" and view["options"] == []
    assert view["processed"] is None and view["remaining"] is None


def test_unknown_current_dimension_is_not_selectable(env):
    env.states[WORLD]["live"]["settings"]["dimensions"] = None
    view = resume_control.plan(WORLD)
    assert view["eligible"] and view["dim"] == embed_config.EMBED_DIM_MAX
    assert view["options"][0]["allowed"] is False and view["options"][0]["warnings"]
    assert view["options"][1]["allowed"] is True


@pytest.mark.parametrize(("requested", "expected"), [(None, (1024, True)), (512, (512, True))])
def test_condition_without_state_ignores_the_measured_dimension(env, monkeypatch, requested, expected):
    _without_state(env, monkeypatch)
    extra = {"requested_dim": requested} if requested else {}
    monkeypatch.setattr(models, "_current", lambda world, system: _settings(dimensions=768, **extra))
    now = resume_control._inspect(WORLD, None)
    assert (now.dim, now.dim_known) == expected and now.live["settings"]["dimensions"] == requested


def test_unknown_destination_is_refused(env, monkeypatch):
    _without_state(env, monkeypatch, target=False)
    view = resume_control.plan(WORLD)
    assert not view["eligible"] and view["token"] == "" and view["options"] == []
    assert view["reason"] == resume_control.reason_text("target_unknown")
    asked = {"rows": 50, "dim": 256, "token": ":" + "0" * 64}
    assert _refused(resume_control.accept, WORLD, *asked.values()) == "target_unknown"
    env.start(asked)
    assert env.run(11)["extraction_snapshot"]["flags"][0]["reason"] == "resume_refused:target_unknown"
    assert WORLD not in env.states and env.sent == [] and env.synced == []


def test_dimension_above_model_maximum_is_not_selectable(env):
    env.states[WORLD]["live"]["settings"].update(provider="openai", model="text-embedding-3-small", url=None, dimensions=1536)
    option = resume_control.plan(WORLD, dim=3072)["options"][-1]
    assert option["dim"] == 3072 and option["allowed"] is False


# ---- 受付 ----

@pytest.mark.parametrize("change", [
    lambda env: setattr(env, "sig", "sig-2"),
    lambda env: env.states[WORLD].update(revision=4),
    lambda env: env.states[WORLD]["live"]["settings"].update(model="other"),
    lambda env: env.row.update(root_path="/moved"),
    lambda env: env.runs.append(_stopped(12)),
])
def test_accept_rejects_old_confirmation(env, change):
    asked = _change()
    change(env)
    assert _refused(resume_control.accept, WORLD, *asked.values()) == "stale"


def test_accept_requires_a_shown_and_sufficient_condition(env):
    asked = _change()
    assert resume_control.accept(WORLD, *asked.values()) == asked
    assert _refused(resume_control.accept, WORLD, 30, 256, asked["token"]) == "not_offered"
    assert _refused(resume_control.accept, WORLD, 50, 256, "x" * 64) == "stale"
    assert _refused(resume_control.accept, WORLD, 50, 256, "30x256" + asked["token"]) == "stale"
    env.blocked = {(50, 256)}
    assert _refused(resume_control.accept, WORLD, *asked.values()) == "no_space"


def test_only_the_chosen_condition_is_estimated_after_showing_all(env):
    asked = _change()
    resume_control.accept(WORLD, *asked.values())
    env.start(asked)
    assert env.selections == [None, (50, 256), (50, 256)] and len(env.synced) == 1


def test_shortage_of_another_condition_does_not_refuse_the_chosen_one(env):
    asked = _change()
    env.blocked, env.unknown = {(20, 1024), (50, 128)}, {(20, 256)}
    assert resume_control.accept(WORLD, *asked.values()) == asked
    assert _refused(resume_control.accept, WORLD, 50, 128, asked["token"]) == "no_space"
    assert _refused(resume_control.accept, WORLD, 20, 256, asked["token"]) == "no_space"


def test_accept_joins_the_same_waiting_request(env):
    asked = _change()
    env.runs.append({"id": 11, "status": "queued", "op": "refresh", "payload": {"resume": asked}, "extraction_snapshot": None})
    assert resume_control.accept(WORLD, *asked.values()) == asked
    assert _refused(resume_control.accept, WORLD, 50, 128, asked["token"]) == "running"


@pytest.mark.parametrize("wrong", [{"confirm_cost": False}, {"confirm_cost": None}, {"rows": 0}, {"rows": 51}, {"dim": 63},
                                   {"dim": "256"}, {"token": ""}])
def test_request_requires_cost_confirmation_and_ranges(wrong):
    with pytest.raises(ValidationError):
        request_models.ResumePlanReq(**{"rows": 50, "dim": 256, "token": "t", "confirm_cost": True, **wrong})


def test_routes_are_admin_only(env, monkeypatch):
    def deny(_user):
        raise HTTPException(403)

    monkeypatch.setattr(base, "_current_user", lambda request: {"uid": "member"})
    monkeypatch.setattr(base, "_require_admin", deny)
    monkeypatch.setattr(dispatch, "_dispatch", lambda *_a, **_kw: pytest.fail("受け付けてはいけない"))
    req = request_models.ResumePlanReq(rows=50, dim=256, token="t", confirm_cost=True)
    for call in (lambda: resume_plan.world_resume_plan(WORLD, None, None, None),
                 lambda: resume_plan.world_resume_start(WORLD, req, None)):
        with pytest.raises(HTTPException) as caught:
            call()
        assert caught.value.status_code == 403


def test_start_queues_an_ordinary_refresh(env, monkeypatch):
    queued = []
    monkeypatch.setattr(base, "_current_user", lambda request: {"uid": "admin"})
    monkeypatch.setattr(base, "_require_admin", lambda user: user)
    monkeypatch.setattr(store, "audit", lambda *_a, **_kw: None)
    monkeypatch.setattr(dispatch, "_dispatch", lambda *args: queued.append(args) or (11, False))
    asked = _change()
    reply = resume_plan.world_resume_start(
        WORLD, request_models.ResumePlanReq(**asked, confirm_cost=True), None)
    assert (reply["world_id"], reply["run_id"], reply["joined"]) == (WORLD, 11, False)
    wid, op, fingerprint, payload = queued[0]
    assert (wid, op, payload) == (WORLD, "refresh", {"resume": asked, "confirm_cost": True, "uid": "admin"})
    assert fingerprint == base._fingerprint({"resume": asked, "confirm_cost": True})   # 依頼者が違っても同じ変更に合流する

    env.sig = "sig-2"
    with pytest.raises(HTTPException) as caught:
        resume_plan.world_resume_start(WORLD, request_models.ResumePlanReq(**asked, confirm_cost=True), None)
    assert caught.value.status_code == 409 and len(queued) == 1


# ---- 実行 ----

def test_worker_saves_conditions_and_keeps_destination(env):
    before = deepcopy(env.states)
    env.start(_change())
    live = env.states[WORLD]["live"]
    assert live["settings"] == {**before[WORLD]["live"]["settings"],
                                "embed_table_max_rows": 50, "dimensions": 256, "requested_dim": 256}
    assert live["id"] != before[WORLD]["live"]["id"]
    assert env.states[OTHER] == before[OTHER]
    assert env.synced == [live]                       # 取り込みは保存した設定で動く
    texts, config = env.sent[0]
    assert len(env.sent) == 1 and texts == ["dimension probe"]
    assert (config["url"], config["model"], config["requested_dim"]) == ("http://ollama:11434", "bge-m3", 256)


def test_rows_only_change_does_not_send(env):
    env.start({"rows": 50, "dim": 1024, "token": resume_control.plan(WORLD, rows=50)["token"]})
    settings = env.states[WORLD]["live"]["settings"]
    assert (settings["embed_table_max_rows"], settings["dimensions"]) == (50, 1024) and "requested_dim" not in settings
    assert env.sent == []
    assert recovery_context.RESTARTED not in env.run(11)["extraction_snapshot"]


def test_worker_creates_state_for_registration_without_one(env, monkeypatch):
    measured = _without_state(env, monkeypatch)
    measured["dim"] = 1024            # 受付のプロセスだけが実測の控えを持つ
    asked = _change()
    measured["dim"] = None
    env.start(asked)
    data = env.states[WORLD]
    assert data["live"]["settings"]["dimensions"] == 256 and data["live"]["status"] == "ready"
    assert data["live"]["legacy_cache"] is True and data["live"]["sig"] is None
    assert env.synced == [data["live"]] and len(env.sent) == 1


def test_changed_destination_without_state_is_refused(env, monkeypatch):
    _without_state(env, monkeypatch)
    asked = _change()
    monkeypatch.setattr(models, "_current", lambda world, system: _settings(dimensions=None, target="別の送信先"))
    env.start(asked)
    assert env.run(11)["extraction_snapshot"]["flags"][0]["reason"] == "resume_refused:target"
    assert WORLD not in env.states and env.sent == [] and env.synced == []


def test_exclusive_is_held_from_saving_to_the_end_of_ingestion(env, monkeypatch):
    held, released = [], []
    save = state.save_resumed

    @contextmanager
    def exclusive(_world, slot, **_kw):
        held.append(slot)
        try:
            yield
        finally:
            held.pop()
            released.append((slot, len(env.synced)))

    def save_resumed(*args):
        assert held == ["A"]
        return save(*args)

    monkeypatch.setattr(binding, "exclusive", exclusive)
    monkeypatch.setattr(state, "save_resumed", save_resumed)
    env.start(_change())
    assert len(env.synced) == 1 and held == []
    assert released and all(done == ("A", 1) for done in released)   # 取り込みの前に放した排他は無い


_LOST_RIGHTS = [
    (lambda env: setattr(env, "user", None), "permission"),
    (lambda env: env.user.update(status="disabled"), "permission"),
    (lambda env: env.user.update(role="user"), "permission"),
    (lambda env: env.user.update(must_change_password=True), "permission"),
    (lambda env: setattr(env, "target_allowed", False), "target"),
]


@pytest.mark.parametrize(("change", "code"), _LOST_RIGHTS)
def test_worker_rechecks_rights_and_destination_before_sending(env, change, code):
    asked = _change()
    change(env)
    before = deepcopy(env.states)
    env.start(asked)
    assert env.states == before and env.sent == [] and env.synced == []
    snapshot = env.run(11)["extraction_snapshot"]
    assert snapshot["flags"][0]["reason"] == f"resume_refused:{code}" and snapshot["stop_reason"] == "low_disk"


@pytest.mark.parametrize(("change", "code"), _LOST_RIGHTS)
def test_restart_after_saving_rechecks_rights_and_destination(env, change, code):
    asked = _change()
    env.start(asked)
    saved = deepcopy(env.states)
    env.run(11).update(status="failed", extraction_snapshot={
        "op": "refresh", "interrupted": True, recovery_context.RESTARTED: True})
    change(env)
    env.start(asked, run_id=12)
    assert env.states == saved and len(env.sent) == 1 and len(env.synced) == 1
    snapshot = env.run(12)["extraction_snapshot"]
    assert snapshot["flags"][0]["reason"] == f"resume_refused:{code}" and snapshot["stop_reason"] == "low_disk"
    assert snapshot[recovery_context.RESTARTED] is True


@pytest.mark.parametrize(("committed", "readable", "code"), [
    (True, True, "saved"), (False, True, "error"), (True, False, "unknown"), (False, False, "unknown")])
def test_lost_save_response_is_not_reported_as_unchanged(env, monkeypatch, committed, readable, code):
    save, lock, locks = state.save_resumed, state.locked, []

    def save_resumed(*args):
        if committed:
            save(*args)
        raise RuntimeError("connection lost")

    def locked(world, **kw):
        locks.append(world)
        if len(locks) > 1 and not readable:
            raise HTTPException(409, "公開操作が進行中です。")
        return lock(world, **kw)

    monkeypatch.setattr(state, "save_resumed", save_resumed)
    monkeypatch.setattr(state, "locked", locked)
    asked = _change()
    env.start(asked)
    assert env.states[WORLD]["live"]["settings"]["dimensions"] == (256 if committed else 1024)
    assert len(env.sent) == 1 and env.synced == []
    run = env.run(11)
    snapshot = run["extraction_snapshot"]
    assert run["status"] == "failed" and snapshot["stop_reason"] == "low_disk"
    assert snapshot["flags"][0]["reason"] == f"resume_refused:{code}"
    assert (recovery_context.RESTARTED in snapshot) is (code != "error")
    assert ("設定を変えずに" in resume_control.reason_text(code)) is (code == "error")
    assert _refused(resume_control.accept, WORLD, *asked.values()) == "stale"   # 同じ確認で二度送らせない
    view = resume_control.plan(WORLD)
    assert view["eligible"] and view["dim"] == (256 if committed else 1024)
    assert len(env.sent) == 1


@pytest.mark.parametrize(("change", "code"), [
    (lambda env: setattr(env, "sig", "sig-2"), "stale"),
    (lambda env: env.blocked.add((50, 256)), "no_space"),
    (lambda env: setattr(env, "answer_dim", 1024), "dimension"),
    (lambda env: env.row.update(last_sig="done"), "published"),
])
def test_refusal_changes_nothing_and_keeps_the_stop(env, change, code):
    asked = _change()
    change(env)
    before = deepcopy(env.states)
    env.start(asked)
    assert env.states == before and env.synced == []
    run = env.run(11)
    snapshot = run["extraction_snapshot"]
    assert run["status"] == "failed" and snapshot["flags"][0]["reason"] == f"resume_refused:{code}"
    assert snapshot["stop_reason"] == "low_disk" and snapshot["interrupted"] is True
    assert snapshot["capacity_stop"]["processed"] == 7
    assert recovery_context.RESTARTED not in snapshot
    message = ingest_messages.last_failure_message("failed", [f["reason"] for f in snapshot["flags"]], [])
    assert resume_control.reason_text(code) in message


def test_refused_token_cannot_be_reused_but_new_one_works(env):
    asked = _change()
    env.answer_dim = 1024
    env.start(asked)
    env.answer_dim = None
    assert _refused(resume_control.accept, WORLD, *asked.values()) == "stale"
    env.start(_change(), run_id=12)
    assert env.states[WORLD]["live"]["settings"]["dimensions"] == 256


def test_failure_after_saving_is_an_ordinary_failure(env):
    env.sync_error = RuntimeError("boom")
    with pytest.raises(world_admin_service.WorldAdminUnavailableError):
        env.start(_change())
    assert env.states[WORLD]["live"]["settings"]["dimensions"] == 256
    assert env.run(11)["status"] == "extracting"      # 閉じるのは最外周の役目


# ---- 再停止・再起動 ----

def test_restart_after_saving_continues_without_rechecking(env):
    asked = _change()
    env.start(asked)
    saved = deepcopy(env.states[WORLD])
    env.run(11).update(status="failed", extraction_snapshot={"op": "refresh", "interrupted": True})
    env.sig, env.blocked = "sig-2", {(50, 256)}
    env.start(asked, run_id=12)
    assert env.states[WORLD] == saved and env.synced == [saved["live"]] * 2
    assert len(env.sent) == 1


def test_restart_before_saving_applies_the_confirmed_change(env):
    asked = _change()
    env.runs.append({"id": 11, "status": "failed", "op": "refresh", "payload": {"resume": asked},
                     "extraction_snapshot": {"op": "refresh", "interrupted": True, recovery_context.RESTARTED: True}})
    env.start(asked, run_id=12)
    assert env.states[WORLD]["live"]["settings"]["dimensions"] == 256
    assert recovery_context.job_of(WORLD, 12) == "ingest:11"   # 同じ変更の続きでは、復旧の上限を数え直さない


def test_second_stop_offers_the_saved_conditions(env):
    env.start(_change())
    env.run(11).update(status="failed", extraction_snapshot=_stopped()["extraction_snapshot"])
    view = resume_control.plan(WORLD)
    assert view["eligible"] and (view["rows"], view["dim"]) == (50, 256)


def test_startup_resume_carries_the_change(env, monkeypatch):
    asked, queued = _change(), []
    payload = {"resume": asked, "confirm_cost": True, "uid": "admin"}
    monkeypatch.setattr(store, "list_worlds_with_interrupted_latest_run", lambda: [
        {"world_id": WORLD, "run_id": 11, "op": "refresh", "stop_reason": None, "payload": payload, "delete_pending": False}])
    monkeypatch.setattr(background, "submit", lambda world, op, fingerprint, body, **_kw: queued.append(
        (world, op, fingerprint, body)) or (12, False))
    monkeypatch.delenv("SHERPA_RESUME_INTERRUPTED", raising=False)
    assert resume.resume_interrupted() == [WORLD]
    # 受付と同じ文字列でないと、画面からの同じ再要求が合流できずに断られる
    assert queued == [(WORLD, "refresh", base._fingerprint({"resume": asked, "confirm_cost": True}), payload)]


def test_changed_dimension_starts_a_new_recovery_job(env):
    assert recovery_context.job_of(WORLD, 10) == "ingest:10"
    env.start(_change())
    assert recovery_context.job_of(WORLD, 11) == "ingest:11"
    env.run(11).update(status="failed", extraction_snapshot={"op": "refresh", "interrupted": True, recovery_context.RESTARTED: True})
    env.runs.append({"id": 12, "status": "extracting", "op": "refresh", "payload": {}, "extraction_snapshot": {"op": "refresh"}})
    assert recovery_context.job_of(WORLD, 12) == "ingest:11"


# ---- 停止の記録 ----

@pytest.mark.parametrize(("reached", "expected"), [
    (("office_md", 3, 10), ("office_md", 3, 7)),
    (("scanning", 500, None), ("scanning", None, None)),
    (None, (None, None, None)),
])
def test_stop_fields_record_only_known_counts(env, reached, expected):
    with binding.select(WORLD, env.states[WORLD]["live"]):
        saved = resume_control.stop_fields(WORLD, background.stop_record(background.LowDiskStop(1)), reached)["capacity_stop"]
    assert (saved["stage"], saved["processed"], saved["remaining"]) == expected
    assert saved["dim"] == 1024 and "ollama" not in json.dumps(saved)


def test_stop_without_state_records_the_destination_pinned_for_the_run(env, monkeypatch):
    del env.states[WORLD]
    monkeypatch.setattr(store, "get_system_settings", lambda: {"target": "始めたときの送信先"})
    monkeypatch.setattr(store, "_read_system_settings_fresh", lambda: {"target": "途中で変えた送信先"})
    monkeypatch.setattr(models, "_current", lambda world, system: _settings(target=system["target"]))
    saved = resume_control.stop_fields(WORLD, background.stop_record(background.LowDiskStop(1)))["capacity_stop"]
    assert saved["target"] == resume_control._target_mark(_settings(target="始めたときの送信先"))


def test_other_interruptions_are_not_capacity_stops(env):
    assert resume_control.stop_fields(WORLD, background.stop_record(background.StopRequested()), ("es_index", 1, 2)) == {}
