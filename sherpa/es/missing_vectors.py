"""ベクトルの無い断片を後から足す（`fill_missing_vectors`）。"""
from __future__ import annotations

import json
import time
from collections import deque
from contextlib import closing, nullcontext
from types import SimpleNamespace

from .. import embedding_choice
from .. import embeddings
from ..ingest import recovery_context, substage
from .. import es_publish
from . import base, indices, checkpoints, embed_ahead, embed_cache, embed_fill, embed_keep, bulk


_MISSING_QUERY = {"term": {"vector_status": "missing"}}
_FILL_SCROLL = "10m"  # 1 ページ（`_EMBED_FLUSH_CHUNKS` 件）の埋め込みが再送で長引いても切れない長さ
_RECOVERY_SCROLL = "24h"  # 接続先の回復を待つ間も切れない長さ（ES の `search.max_keep_alive` の既定の上限）


def count_missing_vectors(world: str) -> int | None:
    """ベクトル無し（`vector_status: missing`）のチャンク数。取れなければ None。"""
    return indices.query_count(base._index(world), _MISSING_QUERY)


def _vector_update_batches(ids: list, vecs: list) -> list:
    """`_update` 用の NDJSON（ベクトルと `vector_status` だけを書く＝本文は触らない）。件数・バイト数で有界に分ける。"""
    out: list = []
    lines: list = []
    n_bytes = 0
    for cid, vec in zip(ids, vecs):
        q = bulk._vector_hex(vec)
        if q is None:
            continue
        action = json.dumps({"update": {"_id": cid}})
        doc = json.dumps({"doc": {"embedding": q, "vector_status": "ok"}})
        pair = len(action) + len(doc) + 2
        if lines and (len(lines) >= 2 * bulk._ES_BULK_BATCH_MAX_DOCS or n_bytes + pair > bulk._ES_BULK_BATCH_MAX_BYTES):
            out.append("\n".join(lines) + "\n")
            lines, n_bytes = [], 0
        lines += [action, doc]
        n_bytes += pair
    if lines:
        out.append("\n".join(lines) + "\n")
    return out


def _updated_count(result, sent: int) -> int:
    """読んだ後に消えた文書（404）は補充済みに数えない。"""
    if not indices.complete_response(result) or type(result.get("errors")) is not bool:
        raise RuntimeError("bulk_unconfirmed")
    if not result["errors"]:
        return sent
    updates = [it["update"] for it in result["items"]]
    if len(updates) != sent:
        raise RuntimeError("bulk_unconfirmed")
    count = 0
    for update in updates:
        if update["status"] == 404:
            continue
        if update.get("error") or not 200 <= update["status"] < 300:
            raise RuntimeError("bulk_errors")
        count += 1
    return count


def _missing_pages(idx: str, keep: str = _FILL_SCROLL):
    """ベクトルの無い断片を scroll で 1 ページずつ `[(ID, 埋め込む文)]` で返す。守ること: 読み終えても途中で閉じても scroll を解放する。"""
    scroll_id = None
    try:
        res = base._req("POST", f"/{idx}/_search?scroll={keep}",
                        {"size": embed_fill._EMBED_FLUSH_CHUNKS, "query": _MISSING_QUERY, "_source": ["text", "vector_text"],
                         "sort": ["_doc"]})
        scroll_id = res.get("_scroll_id")
        while page := indices.scroll_page(res):
            rows = [(h["_id"], (h.get("_source") or {}).get("vector_text") or (h.get("_source") or {}).get("text"))
                    for h in page]
            yield [(i, t) for i, t in rows if isinstance(t, str) and t]
            res = base._req("POST", "/_search/scroll", {"scroll": keep, "scroll_id": scroll_id})
            scroll_id = res.get("_scroll_id") or scroll_id
    finally:
        if scroll_id:
            try:
                base._req("DELETE", "/_search/scroll", {"scroll_id": scroll_id})
            except Exception:
                pass


def _check_fill_space(world: str, missing: int, dim: int) -> None:
    """公開索引を更新する前に、配置が不明なら同居しても足りる場合だけ進める。"""
    from .. import disk_estimate, worlds
    from ..ingest import background

    try:
        needs = disk_estimate.fill_needs(world, missing, dim)
        cache = disk_estimate.fs_of(worlds.semantic_dir(world))
    except background.StopRequested:
        raise
    except Exception as exc:  # noqa: BLE001 — 容量確認の失敗は応答本文を残さず、解除前に止める。
        base._log.warning("es_index: 補充の必要容量を確認できません: world=%s error=%s", world, type(exc).__name__)
        raise background.LowDiskStop(None) from None
    if needs is None or cache.key is None:
        raise background.LowDiskStop(None)
    if cache.free < needs["embed"] + es_publish.MIN_FREE_BYTES:
        raise background.LowDiskStop(cache.free)
    free = indices._es_free_bytes()
    required = es_publish.space_need(0, needs["es"])
    if free is None or free < required:
        raise background.LowDiskStop(free)
    if min(free, cache.free) < required + needs["embed"]:
        es = disk_estimate.local_es_filesystem()
        if es is None or es.key is None:
            raise background.LowDiskStop(None)
        if es.key == cache.key:
            raise background.LowDiskStop(min(free, cache.free, es.free))


def _refresh_filled(idx: str) -> bool:
    """書き足した分を検索に反映する。失敗は投げずに False（反映前の残り件数を正しい値として返させないため）。"""
    try:
        return indices.complete_response(base._req("POST", f"/{idx}/_refresh"))
    except Exception:
        return False


def _fill_target(world: str, settings: dict | None, ingest_no: int) -> tuple:
    """足し直してよい索引かを確かめる。返値 `(何もせずに返す結果, ベクトルの無い断片の数, 埋め込みの設定, 索引の _meta)`。
    足し直してよければ先頭が None、だめなら先頭だけを使う。"""
    if not base.available():
        return {"available": False, "filled": 0, "missing": None, "error": "unavailable"}, None, None, None
    before = count_missing_vectors(world)
    if before is None:
        return {"available": True, "filled": 0, "missing": None, "error": "count_failed"}, None, None, None
    unfilled = {"available": True, "filled": 0, "missing": before}
    if not before or embedding_choice.deferred():
        return unfilled, before, None, None
    sys_s = base._embed_system_settings_snapshot()
    ec = embeddings.cfg(base._settings(settings), system_settings=sys_s)
    if ec is None or ec.get("dim") is None:  # 次元が未実測なら埋め込めない
        return {**unfilled, "skipped": "embedding_not_configured"}, before, None, None
    meta = indices._index_meta(world)
    if meta is None:
        return {**unfilled, "error": "index_missing"}, before, ec, None
    if int(meta.get("ingest_no") or 0) != ingest_no:  # 別の取り込みが入れ替えた索引へは書かない
        return {**unfilled, "skipped": "ingest_no_changed"}, before, ec, meta
    if not es_publish.embed_feature_matches(ec, meta):  # 設定が変わった索引は再索引が作り直す
        return {**unfilled, "skipped": "embed_config_changed"}, before, ec, meta
    return None, before, ec, meta


def _fill_result(world: str, idx: str, filled: int, dim: int, *, refreshed: bool, destination_failed: int | None) -> dict:
    """残りを数え直して返値を作る。全部足し終えていれば、書いたベクトルを flush する。"""
    remaining = count_missing_vectors(world) if refreshed else None
    if filled and remaining == 0:
        bulk.flush_vectors(idx, filled, dim)
    result = {"available": True, "filled": filled, "missing": remaining}
    if remaining is None:
        result["error"] = "count_failed"
    elif remaining and destination_failed:
        result["error"] = "fill_incomplete"
    return result


def fill_missing_vectors(world: str, settings: dict | None = None, *, ingest_no: int) -> dict:
    """ベクトル無しで入れたチャンク（`vector_status: missing`）の埋め込みを取り直し、ベクトルと `vector_status` だけを書き足す。取り込み（変更あり・なし）の最後に呼ぶ。
    設計: docs/design/rag.md「ベクトルの無いチャンク」
    ① 索引の埋め込み素性が今の設定と同じか確かめる（違えば何もしない＝再索引が作り直す） ② scroll で一度に `_EMBED_FLUSH_CHUNKS` 件ずつ読み、埋め込みを取る（キャッシュに入れる）
    ③ 取れたものだけ `_update` で書く（同じ ID への部分更新なので二重にならない）。取れなかったものは missing のまま次回へ。区切り（ページごと）で停止要求を確かめる。
    Infinity の並列が 2 以上なら、応答を待つ間に後ろのページの分を先に送る（`embed_ahead`）。書くのはページの順。
    直近に埋め込みのまとまりが失敗していれば（`_EMBED_COOLDOWN_SEC`）送り先を叩き直さない。
    `ingest_no` は呼び元が見ている索引の取り込みの番号。`_meta.ingest_no` と違えば（別の取り込みが入れ替えた索引へは）書かない。
    接続先の回復を待つ回（`recovery_context`）で、待っても接続先の障害で取れなかった分が残れば `error: fill_incomplete`（成功として扱わせない）。
    返値 `{available, filled, missing, error?, skipped?}`（`missing`＝終了後に残っている件数・取れなければ None）。
    """
    stopped, before, ec, meta = _fill_target(world, settings, ingest_no)
    if stopped is not None:
        return stopped
    ec = recovery_context.attach(world, ec)
    recovering = recovery_context.active(ec)
    last_fail = embed_fill._embed_failed_at.get(world)
    if last_fail is not None and time.monotonic() - last_fail < embed_fill._EMBED_COOLDOWN_SEC:
        return {"available": True, "filled": 0, "missing": before, "skipped": "embed_recently_failed",
                **({"error": "fill_incomplete"} if recovering and embed_fill.destination_failed_recently(world) else {})}
    from ..ingest import background

    embed_fill.begin_run(world)
    guard = embed_fill._EmbedGuard(world)
    filled = 0
    idx = base._index(world)
    waiting: deque = deque()   # `ahead` に渡した断片の ID（処理する順）
    overlapped = embed_ahead.parallel_of(ec) > 1
    check_space = embedding_choice.fill_only() or background.in_run()
    if check_space:
        _check_fill_space(world, before, meta.get("dim"))
    es_publish.set_write_block(idx, False)  # 1 文書の入れ直しが書き込み禁止を外しそこねていても書けるようにする
    refreshed = True
    fill_step = substage.begin("fill_vectors", "ベクトルを足し直しています", total=before, logger=base._embed_log)

    def write(texts: list, **sent) -> bool:
        """1 ページ分の埋め込みを受け取って書く。送り先を見限ったら False（残りは処理しない）。"""
        nonlocal filled
        ids = waiting.popleft()
        if guard.gave_up:
            return False
        sent.pop("cached", None)   # キャッシュにある分も、書くベクトルが要るので引き直す
        if recovering:
            sent["metrics"] = run.measure   # 接続先の障害で取れなかった数を受け取る
        vecs, _reused, _embedded = embed_fill._embed_fill(world, texts, ec, guard, stop_points=True, **sent)
        got = [(i, v) for i, v in zip(ids, vecs) if v is not None]
        for payload in _vector_update_batches([i for i, _v in got], [v for _i, v in got]):
            if overlapped:   # 全ページを読み終えた後や応答待ちの間に来た停止要求でも、書かずに止まる
                checkpoints._stop_point()
            checkpoints._write_space_point(world, embedding=False)
            r = base._req("POST", f"/{idx}/_bulk", payload, ndjson=True)
            filled += _updated_count(r, payload.count("\n") // 2)
        fill_step.tick(filled)
        return not guard.gave_up

    run = SimpleNamespace(ec=ec, measure={}, elapsed_ms=0.0)
    try:
        with (embed_cache.fill_writes(world) if check_space else nullcontext(),
              checkpoints.watch_stop() if overlapped or recovering else nullcontext(),
              closing(embed_ahead.Ahead(world, run, guard, write, check_space=False)) as ahead,
              closing(_missing_pages(idx, **({"keep": _RECOVERY_SCROLL} if recovering else {}))) as pages):
            for rows in pages:
                checkpoints._stop_point()
                if not rows:
                    continue
                if check_space:
                    checkpoints._space_point(world)
                waiting.append([i for i, _t in rows])
                if not ahead.put([t for _i, t in rows]):
                    break
            else:
                ahead.drain()
    except Exception as exc:
        if isinstance(exc, background.StopRequested):
            raise
        if isinstance(exc, embed_keep.EmbedModelMismatch):
            return {"available": True, "filled": filled, "missing": count_missing_vectors(world), "error": "embed_model_mismatch"}
        base._log.warning("es_index: ベクトルの足し直しに失敗しました（次回 sync で再試行）: world=%s %s", world, type(exc).__name__)
        return {"available": True, "filled": filled, "missing": count_missing_vectors(world), "error": "fill_failed"}
    finally:
        if filled:
            refreshed = _refresh_filled(idx)
        fill_step.end()
    return _fill_result(world, idx, filled, ec["dim"], refreshed=refreshed, destination_failed=run.measure.get("destination_failed"))
