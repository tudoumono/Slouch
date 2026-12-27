"""容量不足で止まった初回の取り込みを、表の行数と次元を変えて再開する受付（`GET`／`POST /worlds/{wid}/resume-plan`）。"""
from __future__ import annotations

from fastapi import HTTPException, Query, Request

from sherpa import embed_config, store, world_admin_service
from sherpa.api_models import folders
from sherpa.ingest import resume_control

from . import base, dispatch, models


def _registered_admin(wid: str, request: Request) -> dict:
    user = base._require_admin(base._current_user(request))
    try:
        world_admin_service.ensure_registered(wid)
    except world_admin_service.WorldAdminError as exc:
        raise base._world_admin_http_error(exc) from exc
    return user


def _unavailable(wid: str, exc: Exception) -> HTTPException:
    # 例外の文には接続先が入りうるので、型の名前だけを残す
    base._log.warning("再開の条件を確認できませんでした wid=%s error=%s", wid, type(exc).__name__)
    return HTTPException(503, "再開の条件を確認できませんでした。時間をおいてやり直してください")


@base.worlds_router.get("/worlds/{wid}/resume-plan", tags=["資料フォルダ(World)管理"],
                        response_model=folders.ResumePlanResponse)
def world_resume_plan(
        wid: str, request: Request,
        rows: int | None = Query(None, ge=embed_config.EMBED_TABLE_MAX_ROWS_MIN, le=embed_config.EMBED_TABLE_MAX_ROWS_MAX),
        dim: int | None = Query(None, ge=embed_config.EMBED_DIM_MIN, le=embed_config.EMBED_DIM_MAX)):
    """再開できるかと、条件ごとの容量の見積もりを返す（管理者のみ・読み取り専用・モデルへは送らない）。`rows`／`dim` を渡すと、その条件も並べる。"""
    _registered_admin(wid, request)
    try:
        return resume_control.plan(wid, rows, dim)
    except HTTPException:
        raise
    except Exception as exc:
        raise _unavailable(wid, exc) from exc


@base.worlds_router.post("/worlds/{wid}/resume-plan", tags=["資料フォルダ(World)管理"],
                         response_model=folders.WorldIngestAcceptedResponse, status_code=202)
def world_resume_start(wid: str, req: models.ResumePlanReq, request: Request):
    """確認した条件での再開を即受付する（管理者のみ・背景実行）。設定は、取り込みワーカーが状態を確かめ直してから替える。
    `GET` の後に状態・原本・設定が変わっていれば 409。多重クリックは既存 run へ合流する。
    """
    user = _registered_admin(wid, request)
    try:
        change = resume_control.accept(wid, req.rows, req.dim, req.token)
    except resume_control.Refused as exc:
        raise HTTPException(409, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise _unavailable(wid, exc) from exc
    store.audit(user["uid"], "world.resume_requested", "world", f"world:{wid}",
                detail={"rows": req.rows, "dim": req.dim})
    payload = {"resume": change, "confirm_cost": True, "uid": user["uid"]}
    run_id, joined = dispatch._dispatch(wid, "refresh", resume_control.fingerprint(payload), payload)
    return {"ok": True, "world_id": wid, "run_id": run_id, "joined": joined,
            "note": "既存の再開に合流しました。" if joined
                    else "受け付けました。状況は取り込み状況でご確認ください。"}
