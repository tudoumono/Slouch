"""OCR の断片の埋め込み。送ってよいかの確かめと、1 件も欠けないことの確かめ。
守ること: 取れなかった断片をベクトル無しで入れない。許可の無い・延期中の資料は、保存済みのベクトルだけを使い、送らない。
"""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext

from .. import embed_request, embedding_choice, embeddings, es_publish
from . import base, bulk, embed_fill, embed_keep, ocr_index_guard


def destination(meta: dict) -> dict | None:
    """公開版に保存された接続先を、今の許可で解決する。索引がベクトルを持たない設定なら None。次元の実測のための送信はしない。"""
    system = base._embed_system_settings_snapshot()
    ec = embeddings.cfg(base._settings(None), system_settings=system, probe=False, index_dim=meta.get("dim"))
    if ec is None and embeddings.cloud_selected_but_unavailable(system_settings=system):
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embedding_cloud_unavailable")
    ec, error = es_publish.update_embed_target(ec, meta)
    if error:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, error)
    return ec


def identity(ec: dict | None) -> tuple | None:
    return None if ec is None else tuple(ec.get(key) for key in ("provider", "url", "model", "dim"))


def embed(world: str, texts: list, ec: dict | None, *, job: str, recheck: Callable[[], None]) -> list:
    """`texts` と同じ順のベクトル。`recheck` はまとまりを送る前ごとに呼ぶ（原本・許可・空きが変わっていれば `Halt`）。
    延期もまとまりごとに確かめる。途中で延期になったら、その後に解除されても、この呼び出しの残りでは送らない。"""
    if ec is None:
        return [None] * len(texts)
    deferred = _must_defer(world)
    sending = {**ec, "_recovery_job": job}
    infinity = ec["provider"] == "infinity"
    if texts and not deferred:   # 前の実行の隔離が残ると、接続先を直しても送り直さず held のままになる
        embed_fill.begin_run(world)
    guard = embed_fill._EmbedGuard(world)
    out: list = []
    for start in range(0, len(texts), embed_fill._EMBED_FLUSH_CHUNKS):
        recheck()
        deferred = deferred or _must_defer(world)   # `recheck` の間の変更も拾えるよう、その後で確かめる
        if infinity and not deferred:
            _check_recovery(job)
        group = texts[start:start + embed_fill._EMBED_FLUSH_CHUNKS]
        try:
            with embedding_choice.selected("defer") if deferred else nullcontext():
                vectors, _reused, _embedded = embed_fill._embed_fill(world, group, sending, guard)
        except embed_keep.EmbedModelMismatch:
            raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "embed_model_mismatch") from None
        except embed_request.SendCancelled:
            raise ocr_index_guard.Halt(ocr_index_guard.HELD, "stopped") from None
        # 縮められないベクトルは bulk が黙って missing にするので、送る前に止める
        if len(vectors) != len(group) or any(v is None or bulk._vector_hex(v) is None for v in vectors):
            if deferred:
                raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embedding_deferred")
            if infinity:
                _check_recovery(job, after_failure=True)
            raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embedding_incomplete")
        out.extend(vectors)
    return out


def _check_recovery(job: str, *, after_failure: bool = False) -> None:
    """Infinity の復旧待ち・手動待ちの間は、この仕事から新しく送らない。"""
    try:
        from .. import infinity_recovery
        status = infinity_recovery.status(job)
        state, next_at = status.get("state"), status.get("next_at")
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "infinity_status_unavailable") from exc
    if state == "failed":
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "infinity_failed")
    if state == "manual":
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "infinity_manual")
    if state == "waiting" and (after_failure or not isinstance(next_at, (int, float)) or next_at > time.time()):
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "infinity_waiting")


def _must_defer(world: str) -> bool:
    """この実行の指定か管理者の設定で、送信を止めるべきか。設定を読めなければ、延期を見落として送らないよう `Halt` で止める。"""
    if embedding_choice.deferred():
        return True
    try:
        return _deferred_by_admin(world)
    except Exception as exc:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embedding_choice_unavailable") from exc


def _deferred_by_admin(world: str) -> bool:
    """管理者が埋め込みを後回しにし、まだ費用を確認していないか。
    守ること: 条件は `store.ingest_queue._embedding_payload` と同じにする（OCR だけが確認を飛ばして送らないため）。
    """
    from ..store.db import _KB_ID, _connect, _ensure

    _ensure()
    with _connect() as connection:
        row = connection.execute(
            "SELECT payload->>'embedding' AS choice FROM ingest_runs "
            "WHERE kb_id=%s AND version=%s AND (op IN ('register','refresh') "
            "OR (op='delete' AND status='auto_published')) "
            "AND (payload->>'embedding' IS DISTINCT FROM 'fill' OR status='auto_published') "
            "ORDER BY id DESC LIMIT 1", (_KB_ID, world)).fetchone()
    return bool(row) and row["choice"] == "defer"
