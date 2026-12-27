"""既存の更新処理を公開中の検索データに限定する。"""
import logging
from contextlib import ExitStack, contextmanager

from fastapi import HTTPException

from sherpa import store

from . import binding, manifest, state

_DELETE_WAIT_MS = 10_000
_GUIDE = "登録フォルダの「検索データの公開」で確認してください。"
_log = logging.getLogger("sherpa")


class RegisterRefused(RuntimeError):
    """割り当てた埋め込み先を使えないため、取り込みを始めずに新規登録を断った。"""

    def __init__(self, message, *, reason="infinity_unavailable"):
        super().__init__(message)
        self.reason = reason


def check(world, op, *, data=None, executing=False):
    data = data or state.read(world)
    if not data:
        return
    live = data["live"]
    if data["busy"] or live["status"] != "ready":
        raise HTTPException(409, "公開処理が未完了です。" + _GUIDE)
    if op in {"delete", "rebind"}:
        if data.get("standby") or live["slot"] != "A":
            raise HTTPException(409, "データAを公開し、待機中のデータを削除してください。" + _GUIDE)
        return
    if op not in {"register", "sync", "refresh", "reconvert", "followup"}:
        raise HTTPException(409, "全体の再構築が必要です。" + _GUIDE)
    if op != "followup" and (data["mode"] == "manual" or executing and state.requires_confirmation(world)):
        raise HTTPException(409, "更新には管理者の確認が必要です。" + _GUIDE)


def run(world, op, callback):
    """キュー受付後の公開変更も反映し、処理終了まで同じ対象を使用する。"""
    from sherpa.ingest import resume_control

    resuming = op == "refresh" and resume_control.requested(world)
    if not resuming and not state.read(world):
        row = store.get_world(world) if op in {"sync", "refresh", "rerun"} else None
        if not row or not row.get("last_sig"):
            return callback()
        state.ensure(world)
    with state.locked(world, **({"initialize": False} if resuming else {})) as pair, ExitStack() as held:
        if resuming:
            # 確かめて保存してから取り込みが終わるまで排他を放さない（取り直すと、保存した後に読み取りと競合して始められない）
            held.enter_context(binding.exclusive(world, "A"))
            pair = resume_control.apply(world, pair)
        _, data = pair
        check(world, op, data=data, executing=True)
        live = data["live"]
        wait_ms = _DELETE_WAIT_MS if op == "delete" else 0
        with binding.exclusive(world, live["slot"], wait_ms=wait_ms), binding.select(world, live):
            if binding.secondary(world):
                from .storage import check_schema
                check_schema(world)
            if op in {"reconvert", "followup"}:
                sig, _, _ = manifest.scan(world, state.files(world, live))
                if sig != live["sig"]:
                    raise HTTPException(409, "先に資料の差分を取り込んでください。" + _GUIDE)
            result = callback()
            if op == "delete" and result:
                state.clear(world, locked_state=pair)
            elif (op == "rebind" or _published(result)) and not _confirmed(world, live):
                state.record_update(world, locked_state=pair)
            return result


def _published(result):
    return isinstance(result, dict) and result.get("status") in {"auto_published", "auto_published_with_flags"}


def _confirmed(world, before):
    """中断した初回の再開で、取り込みの成功と一緒に公開記録も確定済みか（`state.first_update`）。"""
    return before["sig"] is None and state.read(world)["live"]["sig"] is not None


def register(world, callback):
    """新規登録で使う接続先や表の区切りを、再開・補充にも引き継ぐ。"""
    if store.list_worlds_db():
        return callback()  # 競合の拒否は登録処理に任せ、既存の公開状態に触れない
    state.clear(world, unregistered=True)  # 登録の無いフォルダに残った公開状態を引き継がない
    settings = _registration_settings(world, store._read_system_settings_fresh())
    if settings is None:
        return callback()
    live = dict(state.new_slot("A", settings), status="ready")
    try:
        # 公開状態は `store.upsert_world` が登録行と一緒に作り、取り込みの成功と一緒に確定する。それまでは DB に何も残さない
        with (state.locked(world, initialize=False), binding.exclusive(world, live["slot"]),
              binding.select(world, live)):
            return callback()
    except BaseException:
        _discard_unregistered(world)
        raise


def _registration_settings(world, system):
    from sherpa import embed_config, embed_infinity, embedding_choice

    from . import models

    rows = embed_config.effective_embed_table_max_rows(system)
    custom = rows != embed_config.EMBED_TABLE_MAX_ROWS_DEFAULT
    if embed_infinity.assignment(system):
        settings = _measured_settings(world, system)
    else:
        from sherpa.ingest import recovery_context

        # 取り込みの `attach` は次元を測った後なので、割り当てを外した続きの run はここで止めないと Ollama へ確認文が出る
        recovery_context.check_before_send(world, lambda: _unassigned_target(system))
        measure = embedding_choice.deferred() or system.get("ollama_embed_dim")
        if not measure and not custom:
            return None
        if measure:
            # 初回の Ollama に限り、作業ワーカーで次元確認用の固定文だけを送る。
            with embedding_choice.selected("normal"):
                config = embed_config.cfg(system_settings=system)
            if not custom and not embedding_choice.deferred() and (not config or config["provider"] != "ollama"):
                return None
            if config and config["provider"] == "ollama" and not config.get("dim"):
                raise RegisterRefused("Ollama の埋め込みの次元を確認できません。", reason="embedding_dim_unknown")
        settings = models._current(world, system)
        if not settings.get("dimensions") and not custom:
            return None
        if not settings.get("provider") and embed_config.cloud_selected_but_unavailable(system):
            raise RegisterRefused("埋め込みの接続先を確認できません。", reason="embedding_cloud_unavailable")
    if custom:
        settings["embed_table_max_rows"] = rows
    return settings


def _unassigned_target(system):
    """Infinity の割り当てが無い登録で送る宛先。後回しの登録で送るのは Ollama の確認文だけなので、ほかの提供元は None。"""
    from sherpa import embed_config, embedding_choice

    config = embed_config.cfg(system_settings=system, probe=False)
    if config and embedding_choice.deferred() and config["provider"] != "ollama":
        return None
    return config


def _measured_settings(world, system):
    """許可を確かめ、次元を測った設定を返す。確かめられなければ、他の接続先を使わずに断る。
    取り込みの run では、同じジョブの復旧の待ちと上限に従って測る（`recovery_context.dimension`）。停止要求と `RecoveryTargetChanged` はそのまま通す。
    """
    from sherpa import embed_config, embed_infinity, embedding_choice
    from sherpa.ingest import background, recovery_context

    from . import models
    settings = models.settings(world)
    if settings["provider"] == embed_infinity.PROVIDER:
        deferred = embedding_choice.deferred()
        in_run = not deferred and background.active_run_id() is not None
        with binding.select(world, state.new_slot("A", settings)):
            # `cfg` に測らせると、ジョブの上限の外で送ってしまう
            config = embed_config.cfg(system_settings=system, probe=not deferred and not in_run)
            if config and in_run:
                # 復旧の確認は今の設定の送り先と照合するので、割り当て先を選んだまま測る
                config = {**config, "dim": recovery_context.dimension(world, config)}
        if config:
            dim = config.get("dim")
            if deferred:
                from ..es import embed_keep
                dim = embed_keep.initial_dimension(world, config)
            if dim:
                return {**settings, "dimensions": dim}
    raise RegisterRefused("割り当てた Infinity の埋め込みを確認できないため、登録を中止しました。"
                          "「AI接続管理」で接続と動作を確認してください。")


def _discard_unregistered(world):
    """登録が取り消されたときだけ公開状態も消す。行が残る場合は、再開時も同じ接続先を使うために残す。"""
    try:
        if not store.get_world(world):
            state.clear(world, unregistered=True)
    except Exception:
        _log.warning("取り消した登録の公開状態を片付けられませんでした: world=%s", world, exc_info=True)


@contextmanager
def ocr_live():
    """OCR は公開済み資料の処理だけを行い、切り替え中は次の巡回まで待つ。"""
    rows = store.list_worlds_db()
    if len(rows) > 1:
        yield False
        return
    with ExitStack() as stack:
        if rows:
            world = rows[0]["world_id"]
            data = state.read(world)
            if data:
                try:
                    stack.enter_context(binding.bind(world, data["live"]))
                except HTTPException as exc:
                    if exc.status_code != 409:
                        raise
                    yield False
                    return
                latest = state.read(world)
                if not latest or latest["live"]["id"] != data["live"]["id"]:
                    yield False
                    return
        yield True
