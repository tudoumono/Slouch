"""容量不足で止まった初回の取り込みを、表の行数と埋め込みの次元を変えて再開するための、状態の確認・確認の印・設定の保存。

① `plan` が再開できるかと条件ごとの見積もりを返す ② `accept` が受付の前に確かめ直す ③ ワーカーが `refresh` から更新を始め、
`publication.updates.run` が取り込みと同じ錠の中で `apply` を呼ぶ。設定は `apply` だけが替える。

守ること: 埋め込みの送信先とモデルは変えない。変えるのは表の行数と次元だけ。
守ること: 替える前に断ったときは設定に触れず、容量不足で止まった記録を引き継ぐ（条件を選び直せるようにする）。
守ること: 確認の印は保存した値だけで作る。プロセスごとの実測の控えを混ぜると、受付とワーカーで食い違う。
守ること: 保存の応答を受け取れなかったときは、読み直して確かめるまで「設定は変えていない」と言わない。
守ること: 分からない数値を 0 にしない。
"""
from __future__ import annotations

import hmac
import json
import logging
import re
import uuid
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import embed_config, store
from . import background, prescan, recovery_context

if TYPE_CHECKING:
    from .resume_estimate import Source

_log = logging.getLogger("sherpa")

_FLAG = "resume_refused"
_STOP_KEY = "capacity_stop"      # 止まった回の `extraction_snapshot` に足す、段・件数・送信先の照合用のハッシュ
_STOPPED_OPS = frozenset({"register", "sync", "refresh", "rerun"})
_LOOKBACK = 50                   # 同じ変更を始めて途中で落ちた回をさかのぼる上限
_LOCK_TIMEOUT_MS = 10_000
_KEPT_FLAGS = 10
_TOKEN = re.compile(r"(?:([0-9]{1,2})x([0-9]{1,4}))?:[0-9a-f]{64}")
_DIM_IN_REQUEST = ("ollama", "infinity")   # 次元を `requested_dim` で指定する提供元（ほかは `dimensions` をそのまま送る）

_REASONS = {
    "missing": "資料フォルダが見つかりません。",
    "published": "すでに公開したことのある資料フォルダです。条件を変えた再開は、初回の取り込みだけで使えます。",
    "publication": "公開処理が未完了か、待機中の検索データがあります。登録フォルダの「検索データの公開」で確認してください。",
    "running": "取り込みが実行中か順番待ちです。終わってから確認してください。",
    "not_low_disk": "直近の取り込みは容量不足で止まっていません。「更新」を使ってください。",
    "deferred": "埋め込みを後回しにした取り込みでは、条件を変えても必要な容量が変わりません。空きを確保してから「更新」を押してください。",
    "no_embedding": "埋め込みを使わない設定のため、変更できる条件がありません。空きを確保してから「更新」を押してください。",
    "target": "埋め込みの接続先かモデルが、取り込みを始めたときと違うか、使えません。「AI接続管理」で確認してください。",
    "target_unknown": "取り込みを始めたときの埋め込みの送信先を確認できません。空きを確保してから「更新」を押してください。",
    "permission": "再開を依頼した管理者の権限を確認できません。有効な管理者が、最新の見積もりを確認してやり直してください。",
    "source": "登録フォルダの資料をすべて確認できません。接続と読み取り権限を確認してください。",
    "stale": "確認した後に、資料・設定・取り込みの状態のどれかが変わりました。最新の見積もりを確認してください。",
    "not_offered": "見積もりに出ていない条件です。条件を指定して見積もり直してください。",
    "no_space": "選んだ条件では空き容量が足りないか、必要な容量を確認できません。",
    "dimension": "埋め込みのモデルが、選んだ次元で応答しませんでした。別の次元を選んでください。",
    "error": "状態を確認できなかったため、設定を変えずに止めました。もう一度見積もりを確認してください。",
    "saved": "選んだ条件は保存済みですが、取り込みの前に止まりました。「更新」を押すと、保存した条件で取り込みます。",
    "unknown": "選んだ条件を保存できたか確認できません。時間をおいて、最新の見積もりで今の条件を確認してください。",
}


class Refused(Exception):
    """再開できない理由。文言は利用者へそのまま返せる。"""

    def __init__(self, code: str):
        super().__init__(reason_text(code))
        self.code = code


def reason_text(code: str) -> str:
    return _REASONS.get(code, _REASONS["error"])


@dataclass
class _Change:
    """この回が運んでいる変更。"""
    world: str
    run_id: int
    rows: int
    dim: int
    token: str
    actor: str | None
    applied: bool = False
    restarted: bool = False      # この回から復旧の識別子を区切った


@dataclass(frozen=True)
class _Stop:
    """容量不足で止まった直近の回。"""
    run_id: int
    snapshot: dict
    restarted: bool              # 同じ変更を始めて途中で落ちた回が、復旧の識別子を区切り済み


@dataclass(frozen=True)
class _Conditions:
    """見積もりと確認の印の材料。"""
    world: str
    row: dict
    data: dict | None
    live: dict
    stop: _Stop
    rows: int
    dim: int
    dim_known: bool
    source: Source               # 原本の署名と明細。この確認の印と見積もりにだけ使う


_change: ContextVar[_Change | None] = ContextVar("ingest_resume_change", default=None)


def requested(world: str) -> bool:
    """実行中の回が、この資料フォルダの条件を変えた再開か。"""
    change = _change.get()
    return change is not None and change.world == world


def fingerprint(payload: dict) -> str:
    """受付の合流を判定する文字列。画面からの受付と起動時の再開で同じ値にする。
    依頼者（`uid`）は含めない。含めると、起動時に積み直した依頼へ同じ変更の再要求が合流できない。"""
    return json.dumps({key: payload.get(key) for key in ("resume", "confirm_cost")}, sort_keys=True, ensure_ascii=False)


# ---- 停止の記録 ----

def stop_fields(world: str, stop: dict, reached: tuple | None = None) -> dict:
    """中断した回の記録に足す欄。`stop` は `background.stop_record` の結果、`reached` は最後に進んだ `(段, 済み, 全体)`。"""
    change = _change.get()
    fields: dict = {recovery_context.RESTARTED: True} if change is not None and change.restarted else {}
    if stop.get("stop_reason") != background.LOW_DISK_STOP_REASON:
        return fields
    stage, done, total = reached or (None, None, None)
    known = type(done) is int and type(total) is int and 0 <= done <= total
    fields[_STOP_KEY] = {"stage": stage, "processed": done if known else None,
                         "remaining": total - done if known else None, **_target_facts(world)}
    return fields


def _target_facts(world: str) -> dict:
    """止まったときの送信先の照合用のハッシュと次元。読めなくても停止の記録は残す。"""
    from ..publication import binding, state
    try:
        # 公開状態が無ければ、取り込みの間固定した設定を見る（途中で変えられた設定を、送った先として残さない）
        live = (binding.current(world) or (state.read(world) or {}).get("live")
                or _implicit_live(world, store.get_system_settings()))
        with binding.select(world, live):
            config = embed_config.cfg(probe=False) or {}
        return {"target": _target_mark(live["settings"]), "dim": config.get("dim")}
    except Exception as exc:
        _log.warning("容量不足で止まったときの埋め込みの設定を記録できませんでした: world=%s error=%s", world, type(exc).__name__)
        return {}


def _target_mark(settings: dict) -> str:
    from ..publication import manifest
    return manifest.digest([settings.get(key) for key in ("provider", "model", "target")])


def _facts(snapshot: dict) -> dict:
    """止まった段と件数。記録の無い版で止まった回は、段の時刻から段だけを読む。"""
    saved = snapshot.get(_STOP_KEY)
    if isinstance(saved, dict):
        return saved
    timings = snapshot.get("stage_timings")
    started = {stage: value.get("started_at") or "" for stage, value in timings.items()
               if isinstance(value, dict)} if isinstance(timings, dict) else {}
    return {"stage": max(started, key=started.get) if started else None, "processed": None, "remaining": None}


# ---- 状態の確認 ----

def _last_stop(world: str, *, before: int | None = None, token: str | None = None) -> _Stop:
    """直近の回が容量不足の中断ならその回。`token` があれば、同じ変更を始めて途中で落ちた回は飛ばす。"""
    from ..store import ingest_history
    restarted = False
    for run in ingest_history.list_recent_run_requests(world, _LOOKBACK if token else 1, before=before):
        snapshot = run["extraction_snapshot"] if isinstance(run["extraction_snapshot"], dict) else {}
        payload = run["payload"] if isinstance(run["payload"], dict) else {}
        if run["status"] in ("queued", "extracting"):
            raise Refused("running")
        interrupted = run["status"] == "failed" and snapshot.get("interrupted") is True
        low_disk = snapshot.get("stop_reason") == background.LOW_DISK_STOP_REASON
        if token and interrupted and not low_disk and (payload.get("resume") or {}).get("token") == token:
            restarted = restarted or snapshot.get(recovery_context.RESTARTED) is True
            continue
        if not (interrupted and low_disk and (snapshot.get("op") or run["op"]) in _STOPPED_OPS):
            raise Refused("not_low_disk")
        if payload.get("embedding") in ("defer", "fill"):
            raise Refused("deferred")
        return _Stop(run["id"], snapshot, restarted)
    raise Refused("not_low_disk")


def _implicit_live(world: str, system: dict) -> dict:
    """公開状態を作らずに登録した資料フォルダが、設定 `system` の「更新」で使う設定。保存はしない。
    `legacy_cache` は、公開状態の無い間に作った埋め込みのキャッシュを同じ鍵で使い続けるために付ける。"""
    from ..publication import models, state
    settings = models._current(world, system)
    if settings.get("provider") in _DIM_IN_REQUEST:   # 指定が無いときの次元は、このプロセスの実測の控えなので使わない
        settings = {**settings, "dimensions": settings.get("requested_dim")}
    return dict(state.new_slot("A", settings), status="ready", legacy_cache=True)


def _unpublished_live(world: str, row: dict, data: dict | None) -> dict:
    from fastapi import HTTPException

    from ..publication import updates
    # 公開の窓に入ると署名と同期時刻が入る。入った後は一部が見えているので、初回として扱わない
    if any(row.get(key) is not None for key in ("last_sig", "last_synced_at", "last_manifest")):
        raise Refused("published")
    if data is None:
        return _implicit_live(world, store._read_system_settings_fresh())
    live = data["live"]
    if live.get("sig") is not None or live.get("published_at"):
        raise Refused("published")
    if data["busy"] or data.get("standby") or live["slot"] != "A" or live["status"] != "ready":
        raise Refused("publication")
    try:
        updates.check(world, "refresh", data=data)
    except HTTPException as exc:
        raise Refused("publication") from exc
    return live


def _check_target(world: str, live: dict) -> None:
    """`live` の送信先を、今の設定と許可で使えることを確かめる。モデルへは送らない。"""
    from ..publication import binding
    with binding.select(world, live):
        if embed_config.cfg(system_settings=store._read_system_settings_fresh(), probe=False) is None:
            raise Refused("target")


def _current_dim(world: str, live: dict, stop: _Stop, *, pinned: bool) -> tuple[int, bool]:
    """送信先が使えることを確かめ、`(今の次元, 分かっているか)` を返す。分からなければ見積もりと同じ上限で見る。モデルへは送らない。
    `pinned`＝送信先が公開状態に保存してある。保存も止まったときの控えも無ければ、今の設定が始めたときの送信先か分からないので断る。"""
    settings = live["settings"]
    if not settings.get("provider"):
        raise Refused("no_embedding")
    recorded = _facts(stop.snapshot)
    if recorded.get("target") is None and not pinned:
        raise Refused("target_unknown")
    if recorded.get("target") not in (None, _target_mark(settings)):
        raise Refused("target")
    _check_target(world, live)
    for dim in (settings.get("dimensions"), recorded.get("dim")):
        if type(dim) is int and dim > 0:
            return dim, True
    return embed_config.EMBED_DIM_MAX, False


def _inspect(world: str, data: dict | None, *, before: int | None = None, token: str | None = None) -> _Conditions:
    from . import resume_estimate, source_scan
    row = store.get_world(world)
    if not row:
        raise Refused("missing")
    live = _unpublished_live(world, row, data)
    stop = _last_stop(world, before=before, token=token)
    dim, known = _current_dim(world, live, stop, pinned=data is not None)
    source = resume_estimate.Source.of(
        source_scan.world_state(world, progress=prescan.counter("原本の一覧を確認しています")))
    if source.sig is None or not source.complete:
        raise Refused("source")
    return _Conditions(world, row, data, live, stop, embed_config.effective_embed_table_max_rows(live["settings"]),
                       dim, known, source)


# ---- 見積もりと確認の印 ----

def _options(now: _Conditions, asked: tuple[int, int] | None, selected: tuple[int, int] | None = None) -> list[dict]:
    """見せる条件の見積もり。`selected` があれば、見せた条件に含まれるときだけ、その 1 つを照合して返す。"""
    from ..publication import binding
    from . import resume_estimate
    rows, dim = asked or (None, None)
    with binding.select(now.world, now.live):
        found = resume_estimate.options(now.world, rows=now.rows, dim=now.dim, requested_rows=rows, requested_dim=dim,
                                        source=now.source, selected=selected)
    return [_checked(now, option) for option in found]


def _checked(now: _Conditions, option: dict) -> dict:
    """見積もりに、状態から分かる制限を重ねる。容量の数値が欠けた条件は選ばせない。"""
    settings, warnings = now.live["settings"], list(option.get("warnings") or [])
    allowed = option.get("allowed") is True and all(
        type(option.get(key)) is int for key in ("peak_bytes", "free_bytes", "margin_bytes"))
    if option["dim"] == now.dim and not now.dim_known:
        allowed = False
        warnings.append("今の次元を確認できていないため上限で見積もっています。この次元は選べません。")
    elif option["dim"] != now.dim:
        warnings.append("モデルがこの次元に対応しているかは、再開したときに決まった短い文を送って確かめます。")
    if settings["provider"] not in _DIM_IN_REQUEST and option["dim"] > embed_config.openai_model_max_dim(settings.get("model")):
        allowed = False
        warnings.append("モデルの最大の次元を超えています。")
    return {**option, "allowed": allowed, "warnings": warnings}


def _token(now: _Conditions, asked: tuple[int, int] | None) -> str:
    """確認した状態の印。どの条件を見せたかも含め、見せていない条件では通さない。"""
    from ..publication import manifest
    shown = f"{asked[0]}x{asked[1]}" if asked else ""
    saved = [now.data["revision"], now.live["id"]] if now.data else None
    return shown + ":" + manifest.digest([
        now.world, now.row["root_path"], now.row["created_at"].timestamp(), now.stop.run_id, saved,
        now.live["settings"], now.rows, now.dim, now.dim_known, now.source.sig, shown])


def _confirm(now: _Conditions, rows: int, dim: int, token: str) -> None:
    match = _TOKEN.fullmatch(token)
    if match is None:
        raise Refused("stale")
    asked = (int(match[1]), int(match[2])) if match[1] else None
    if not hmac.compare_digest(_token(now, asked), token):
        raise Refused("stale")
    option = next(iter(_options(now, asked, (rows, dim))), None)
    if option is None:
        raise Refused("not_offered")
    if not option["allowed"]:
        raise Refused("no_space")


def plan(world: str, rows: int | None = None, dim: int | None = None) -> dict:
    """再開できるか、止まった段と件数、条件ごとの見積もり。何も書かず、モデルへも送らない。"""
    from ..publication import state
    data = state.read(world)
    settings = data["live"]["settings"] if data else {}
    view = {"eligible": False, "reason": "", "stage": "", "processed": None, "remaining": None,
            "rows": embed_config.effective_embed_table_max_rows(settings), "dim": settings.get("dimensions"),
            "token": "", "options": []}
    try:
        now = _inspect(world, data)
        asked = None if rows is None and dim is None else (rows or now.rows, dim or now.dim)
        options = _options(now, asked)
    except Refused as exc:
        return {**view, "reason": str(exc)}
    facts = _facts(now.stop.snapshot)
    return {**view, "eligible": True, "rows": now.rows, "dim": now.dim, "token": _token(now, asked), "options": options,
            "reason": "" if any(o["allowed"] for o in options) else "今の空き容量で再開できる条件がありません。空きを確保してください。",
            "stage": facts.get("stage") or "unknown", "processed": facts.get("processed"), "remaining": facts.get("remaining")}


def accept(world: str, rows: int, dim: int, token: str) -> dict:
    """受付の前の確かめ。依頼に載せる変更を返す。同じ変更の依頼が待っている・動いているなら、合流できるように確かめずに返す。"""
    from ..publication import state
    from ..store import ingest_history
    change = {"rows": rows, "dim": dim, "token": token}
    for run in ingest_history.list_recent_run_requests(world, 1):
        if run["status"] in ("queued", "extracting") and (run["payload"] or {}).get("resume") == change:
            return change
    _confirm(_inspect(world, state.read(world)), rows, dim, token)
    return change


# ---- 実行 ----

def refresh(world: str, payload: dict, run_id: int) -> None:
    """ワーカーの `refresh` の入口。取り込みに入る前に止めたときは、止まった記録を引き継いで回を閉じる。"""
    from .. import world_admin_service
    asked = payload["resume"]
    change = _Change(world, run_id, asked["rows"], asked["dim"], asked["token"], payload.get("uid"))
    active = _change.set(change)
    try:
        world_admin_service.refresh(world, run_id=run_id)
    except background.StopRequested:
        raise
    except Exception as exc:
        cause = exc if isinstance(exc, Refused) else exc.__cause__
        if isinstance(cause, Refused):
            _record_refused(change, cause.code, cause, saved=change.applied)
        elif change.applied:
            raise
        else:
            saved = _saved(change)
            _record_refused(change, {True: "saved", False: "error", None: "unknown"}[saved], cause or exc, saved=saved)
    finally:
        _change.reset(active)


def _holds(data: dict | None, change: _Change) -> bool:
    """公開状態が、この変更を保存したものか。"""
    return (((data or {}).get("live") or {}).get("resume") or {}).get("token") == change.token


def _saved(change: _Change) -> bool | None:
    """途中で失敗した変更が保存されたか。確かめられなければ None。
    公開の錠を取り直してから読む（切れた接続の確定が終わる前の値を、未保存と読み違えない）。"""
    from ..publication import state
    try:
        with state.locked(change.world, initialize=False) as (_, data):
            return _holds(data, change)
    except Exception as exc:
        _log.warning("条件を変えた再開の設定が保存されたか確認できませんでした: world=%s run_id=%s error=%s",
                     change.world, change.run_id, type(exc).__name__)
        return None


def _check_actor(change: _Change) -> None:
    """依頼した利用者が、今も有効な管理者かを確かめる（受付から実行までの間に外された権限で送らない）。"""
    from .. import auth
    if auth.auth_disabled():
        return
    user = (store.get_user(change.actor) if change.actor else None) or {}
    if user.get("status") != "active" or user.get("role") != "admin" or user.get("must_change_password"):
        raise Refused("permission")


def apply(world: str, pair: tuple) -> tuple:
    """確かめ直してから設定を保存し、`(接続, 保存した公開状態)` を返す。`publication.state.locked` と、データ A の排他の中で呼ぶ。
    同じ変更が保存済みなら（保存した後に落ちた回の続き）、権限と送信先だけを確かめて続ける。
    """
    from ..publication import state
    change = _change.get()
    conn, data = pair
    if _holds(data, change):
        change.applied = True
        _check_actor(change)
        _check_target(world, data["live"])
        return pair
    with store.world_lock(world, timeout_ms=_LOCK_TIMEOUT_MS):
        now = _inspect(world, data, before=change.run_id, token=change.token)
        _confirm(now, change.rows, change.dim, change.token)
        live = {**deepcopy(now.live), "id": str(uuid.uuid4()), "settings": _changed_settings(now, change),
                "resume": {"token": change.token, "run_id": change.run_id}}
        _check_actor(change)          # 原本の走査と見積もりには時間がかかるので、送る直前に確かめる
        _check_target(world, live)
        if change.dim != now.dim:
            if not now.stop.restarted:   # 前の次元の控えと照合させない。同じ変更の続きでは区切らず、復旧の上限を数え直さない
                store.update_ingest_run_snapshot(change.run_id, {recovery_context.RESTARTED: True})
                change.restarted = True
            _measure(world, live, change.dim)
        data = state.save_resumed(conn, world, data, live, change.actor)
    change.applied = True
    _log.info("容量不足で止まった初回の取り込みを、条件を変えて再開します: world=%s run_id=%s rows=%s->%s dim=%s->%s",
              world, change.run_id, now.rows, change.rows, now.dim, change.dim)
    return conn, data


def _changed_settings(now: _Conditions, change: _Change) -> dict:
    settings = {**now.live["settings"], "embed_table_max_rows": change.rows, "dimensions": change.dim}
    if change.dim != now.dim and settings["provider"] in _DIM_IN_REQUEST:
        settings["requested_dim"] = change.dim
    return settings


def _measure(world: str, live: dict, dim: int) -> None:
    """資料を含まない決まった文を 1 件送り、応答の次元が `dim` であることを確かめる。"""
    from .. import embed_request, embeddings
    from ..publication import binding
    with binding.select(world, live):
        config = embed_config.cfg(probe=False, index_dim=dim)
        if config is None:
            raise Refused("target")
        if config["provider"] == "infinity":
            try:
                got = recovery_context.dimension(world, {**config, "dim": None})
            except recovery_context.RecoveryTargetChanged as exc:
                raise Refused("target") from exc
        else:
            vectors = embeddings.embed(["dimension probe"], {**config, "dim": dim}, world=world,
                                       deadline_s=embed_request.request_timeout(config))
            got = len(vectors[0]) if vectors else None
    if got != dim:
        raise Refused("dimension")


def _record_refused(change: _Change, code: str, cause: BaseException, *, saved: bool | None) -> None:
    """取り込みを始めずに回を閉じる。`saved`＝変更が保存済みか（None は不明）。"""
    from .. import webhooks
    from . import replace_guard
    _log.warning("条件を変えた再開を始めませんでした（設定の保存: %s）: world=%s run_id=%s reason=%s error=%s",
                 {True: "済み", False: "していない", None: "不明"}[saved],
                 change.world, change.run_id, code, type(cause).__name__)
    snapshot: dict = {"op": "refresh", "changed": False,
                      "flags": [{"doc": None, "action": "blocked", "reason": f"{_FLAG}:{code}"}]}
    try:
        stop = _last_stop(change.world, before=change.run_id, token=change.token)
    except Refused:
        stop = None
    if stop is not None:
        flags = [f for f in stop.snapshot.get("flags") or [] if isinstance(f, dict) and f.get("doc") is None
                 and f.get("action") == "warn" and not str(f.get("reason")).startswith(_FLAG)]
        snapshot["flags"] += flags[:_KEPT_FLAGS]
        snapshot.update({"interrupted": True, "stop_reason": background.LOW_DISK_STOP_REASON, _STOP_KEY: _facts(stop.snapshot)})
        # 新しい次元を控えた回（途中で落ちた回か、保存したかもしれないこの回）で区切り、次の更新を前の次元の控えと照合させない
        if stop.restarted or saved is not False and change.restarted:
            snapshot[recovery_context.RESTARTED] = True
    replace_guard.finish_run(change.world, change.run_id, status="failed", nothing_swapped=True, extraction_snapshot=snapshot)
    if stop is None:
        webhooks.notify_run_terminal(change.world, change.run_id, "refresh", "failed")
