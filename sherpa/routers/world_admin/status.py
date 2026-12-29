"""取り込み状況・件数の数え直し・OCR の追加埋め込みの再開（`GET /worlds/{wid}/status`・`POST /worlds/{wid}/recount`・`POST /worlds/{wid}/ocr-followup/retry`）。"""
from __future__ import annotations

import stat
import time
from pathlib import Path

import psycopg
from fastapi import HTTPException, Request

from sherpa import corpus_docs, infinity_recovery, store, text_encoding, worlds
from sherpa.ingest import ocr_engine, ocr_followup, ocr_switch, recovery_context, resolve_settings
from sherpa.api_models import folders
from sherpa.store import ocr_remaining

from . import base, run_summary, source_reach

# 画面へ返す項目だけを選ぶ（記録側に項目が増えても、そのまま外へ出さない）。
_RECOVERY_KEYS = ("state", "reason", "first_reason", "last_reason", "limit", "consecutive", "total_checks",
                  "wait_seconds", "resumes", "next_at")
_FOLLOWUP_KEYS = ("state", "reason", "pending", "failed", "done", "bytes_added")

# 画面は状態を繰り返し読むので、識別子を決めるための履歴の照会は資料フォルダごとにこの間隔まで省く。
# 期限を置くのは、run の作成直後で操作の種類がまだ記録されていないと、再開と判定できないことがあるため。
_RECOVERY_JOB_TTL = 30.0
_recovery_jobs: dict[str, tuple[int, str, float]] = {}  # wid -> (run_id, 識別子, 期限)


@base.worlds_router.get("/worlds/{wid}/status", tags=["資料フォルダ(World)管理"], response_model=folders.WorldStatusResponse)
def world_status(wid: str, request: Request):
    """資料フォルダの取り込み状況（読み取り専用）。何件インデックスされ、何が未対応で、グラフに何ノード出来たかを返す。
    参照元の到達確認は、登録された `root_path` への `stat(follow_symlinks=False)` 1 回と `stat.S_ISDIR` だけで行う（status はフォルダを歩かない）。
    """
    base._require_admin(base._current_user(request))
    if not base.valid_world(wid):
        raise HTTPException(422, "不正な識別子")
    try:
        row = store.get_world_status_row(wid)
    except Exception as e:
        raise HTTPException(503, base._INGEST_UNAVAILABLE_MESSAGE) from e
    if not row:
        raise HTTPException(404, "資料フォルダが見つかりません")
    try:
        summary = run_summary._ingest_summary(wid, row, run_summary._run_state_cached(wid))
    except Exception as e:
        raise HTTPException(503, base._INGEST_UNAVAILABLE_MESSAGE) from e
    # 取り込み中は画面が繰り返し読むので、参照元が応答しなくても DB の進捗を返す
    reach = source_reach.is_directory_shared if summary.get("ingest_active") else source_reach.is_directory
    source_reachable = reach(row["root_path"])
    if not source_reachable:
        for action, state in summary["actions"].items():
            if action != "delete" and state["allowed"]:
                state.update(allowed=False, reason="参照元フォルダへの接続を確認してください。")
    return {"ok": True, "source_reachable": source_reachable, "world_id": wid, "label": row.get("label"), "root_path": row.get("root_path"),
            "last_synced_at": str(row["last_synced_at"]) if row.get("last_synced_at") else None,
            "resolve_settings_pending": resolve_settings.pending(row),
            "ocr_remaining": _ocr_remaining(wid),
            "ingest_recovery": _ingest_recovery(wid, summary.get("last_run_id")),
            "ocr_followup": _ocr_followup(wid),
            **summary}


def _recovery_job(wid: str, run_id: int) -> str:
    """最新の回が使う復旧の識別子。再開した回は中断前の最初の番号で記録されるので、記録側と同じ `job_of` で決める。"""
    now = time.monotonic()
    cached = _recovery_jobs.get(wid)
    if cached and cached[0] == run_id and now < cached[2]:
        return cached[1]
    job = recovery_context.job_of(wid, run_id)
    _recovery_jobs[wid] = (run_id, job, now + _RECOVERY_JOB_TTL)
    return job


def _recovery_guidance(found: dict) -> str | None:
    """人の対応が要る状態での手順。最後の原因で、先に確かめるものを変える。"""
    if found.get("state") not in ("manual", "failed"):
        return None
    cause = str(found.get("last_reason") or "")
    if cause in ("http_401", "http_403"):
        check = "Infinity の認証（API キー）と権限の設定を確認してください。"
    elif cause in ("timeout", "transport", "http_429") or cause.startswith("http_5"):
        check = "Infinity が動いているか、混み合っていないか、このサーバーから接続できるかを確認してください。"
    elif cause.startswith("http_"):
        check = "Infinity の接続先とモデルの設定を確認してください。"
    else:
        check = "Infinity の稼働状況と設定、サーバーのログを確認してください。"
    return check + "その後、取り込みが動いていなければ、「資料を取り込む」か「不足分を作成」でやり直せます。"


def _ingest_recovery(wid: str, run_id: int | None) -> dict:
    """最新の回の Infinity の復旧待ち。記録が無ければ `available=True` だけ、読めなければ `available=False` だけを返す。"""
    if run_id is None:
        return {"available": True}
    try:
        found = infinity_recovery.status(_recovery_job(wid, run_id))
        if not found:
            return {"available": True}
        return {"available": True, **{key: found.get(key) for key in _RECOVERY_KEYS},
                "guidance": _recovery_guidance(found)}
    except Exception as e:
        # 例外の文には接続先や本文が入りうるので、型の名前だけを残す。
        base._log.warning("Infinity の復旧の状態を読めませんでした wid=%s run=%s error=%s", wid, run_id, e.__class__.__name__)
        return {"available": False}


def _ocr_followup(wid: str) -> dict:
    """OCR で読めた文字の追加埋め込みの残り・済み・失敗。項目が欠けた・件数が数でない応答も 0 件とみなさず `available=False` にする。"""
    try:
        found = ocr_followup.summary(wid)
        if not all(isinstance(found[key], int) for key in ("pending", "failed", "done")):
            raise TypeError("件数が数ではありません")
        return {"available": True, **{key: found[key] for key in _FOLLOWUP_KEYS}}
    except Exception as e:
        base._log.warning("OCR の追加埋め込みの状態を読めませんでした wid=%s error=%s", wid, e.__class__.__name__)
        return {"available": False}


def _ocr_remaining(wid: str) -> dict:
    """OCR の残りの件数と、かかる時間の見込み。数え損ねたら `counted=False` だけを返す（状況の応答全体は落とさない）。"""
    try:
        return ocr_remaining.summary(wid, ocr_engine.profile_hash(), enabled=ocr_switch.enabled())
    except Exception:
        base._log.warning("OCR の残りを数えられませんでした wid=%s", wid, exc_info=True)
        return {"counted": False}


@base.worlds_router.post("/worlds/{wid}/recount", tags=["資料フォルダ(World)管理"], response_model=folders.WorldRecountResponse)
def world_recount(wid: str, request: Request):
    """取り込み集計を明示的にやり直す（唯一の明示的な実走査）。
    `GET /worlds/{wid}/status` はキャッシュを読むだけなので、件数をまだ確認していない world や手動でファイルを触った world を最新化したいときに呼ぶ。参照元フォルダを 1 回走査して集計を更新するだけで、グラフ/台帳/ES には触れない。走査中に取り込み・付け替えが入って世代が変わっていたら 409 で終え（再試行しない）、参照元が消失・置換された場合や走査自体の失敗は 503 とし、集計結果を保存しない。
    """
    base._require_admin(base._current_user(request))
    if not base.valid_world(wid):
        raise HTTPException(422, "不正な識別子")
    try:
        # ① 短いロックで binding と世代を読む
        with store.world_lock(wid, timeout_ms=base._EXTRACT_LOCK_TIMEOUT_MS):
            row = store.get_world(wid)
            if not row:
                raise HTTPException(404, "資料フォルダが見つかりません")
            if not worlds.world_dir(wid):
                raise HTTPException(503, "参照元フォルダにアクセスできません")
            root_path, sig = row["root_path"], row.get("last_sig")
            created_at, updated_at = row.get("created_at"), row.get("updated_at")
            last_synced_at = row.get("last_synced_at")
            last_scan_report_at = row.get("last_scan_report_at")
        # ② ロック外で root を固定して走査する（走査中に排他ロックを持たない）
        pre_stat = Path(root_path).lstat()
        if not stat.S_ISDIR(pre_stat.st_mode):
            raise HTTPException(503, "参照元フォルダにアクセスできません")
        with worlds.pin_world_root(wid, root_path):
            report = text_encoding.stamp_detect_version(corpus_docs.scan_report(wid))
        post_stat = Path(root_path).lstat()
        if not stat.S_ISDIR(post_stat.st_mode):
            raise HTTPException(503, "走査中に参照元フォルダが変化しました。もう一度お試しください")
        if (pre_stat.st_dev, pre_stat.st_ino) != (post_stat.st_dev, post_stat.st_ino):
            raise HTTPException(503, "走査中に参照元フォルダが変化しました。もう一度お試しください")
        # ③ 短いロックで世代が変わっていない場合だけ保存する
        with store.world_lock(wid, timeout_ms=base._EXTRACT_LOCK_TIMEOUT_MS):
            if not store.set_scan_report_if_unchanged(
                    wid, report, expected_root_path=root_path, expected_sig=sig,
                    expected_created_at=created_at, expected_updated_at=updated_at,
                    expected_last_synced_at=last_synced_at,
                    expected_last_scan_report_at=last_scan_report_at):
                raise HTTPException(409, "他の取り込み処理と競合しました。もう一度お試しください")
    except HTTPException:
        raise
    except psycopg.errors.LockNotAvailable as e:
        raise HTTPException(409, "他の取り込み処理と競合しています。しばらくしてから再試行してください") from e
    except Exception as e:
        raise HTTPException(503, f"集計に失敗しました: {e.__class__.__name__}") from e
    return {"ok": True, "world_id": wid, **run_summary._ingest_summary_after_mutation(wid)}


@base.worlds_router.post("/worlds/{wid}/ocr-followup/retry", tags=["資料フォルダ(World)管理"],
                         response_model=folders.OcrFollowupRetryResponse)
def world_ocr_followup_retry(wid: str, request: Request):
    """止まった OCR の追加埋め込みを、指定した資料フォルダの分だけ再開する（管理者のみ）。`resumed` は再開した件数。"""
    base._require_admin(base._current_user(request))
    if not base.valid_world(wid):
        raise HTTPException(422, "不正な識別子")
    try:
        row = store.get_world_status_row(wid)
    except Exception as e:
        raise HTTPException(503, base._INGEST_UNAVAILABLE_MESSAGE) from e
    if not row:
        raise HTTPException(404, "資料フォルダが見つかりません")
    try:
        resumed = ocr_followup.retry(wid)
    except Exception as e:
        base._log.warning("OCR の追加埋め込みを再開できませんでした wid=%s error=%s", wid, e.__class__.__name__)
        raise HTTPException(503, "OCR の追加埋め込みを再開できませんでした。時間をおいてやり直してください") from e
    return {"ok": True, "world_id": wid, "resumed": resumed}
