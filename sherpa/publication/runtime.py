"""管理操作から既存の取り込み・検索経路を使う。"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import HTTPException

from sherpa import disk_estimate, embed_config, es_publish, scope_sel, store, worlds
from sherpa.es import indices, missing_vectors
from sherpa.ingest import source_guard, world_neo4j, world_neo4j_meta
from sherpa.store import failed_docs

from . import binding, cache, storage
from .models import changed, existing, settings  # noqa: F401


def _size(world):
    root = worlds.derived_dir(world)
    cached = storage.size(worlds.semantic_dir(world))
    size = storage.size(root) - cached + (indices.store_bytes(world) or 0)
    return size, cached


def _local_sizes(world):
    root = worlds.derived_dir(world)
    cached = storage.size(worlds.semantic_dir(world))
    return 2 * (storage.size(root) - cached), cached


def capacity(world, data):
    with binding.select(world, data["live"]):
        disk = disk_estimate.fs_of(worlds.derived_dir(world))
        cache_disk = disk_estimate.fs_of(worlds.semantic_dir(world))
        derived, cached = _local_sizes(world)
    return {"free_bytes": disk.free if disk.key else None,
            "required_bytes": max(64 << 20, derived + (cached + es_publish.MIN_FREE_BYTES if disk.key == cache_disk.key else 0)),
            "shared_bytes": cache.shared_bytes(world, data) if data.get("standby") else 0}


def _integrity(world, slot, row):
    issues = []
    if not row or not row.get("last_sig") or row["last_sig"] != slot.get("sig"):
        issues.append("取り込みの記録と原本の印が一致しません。")
    meta, failed = indices._index_meta_read(world)
    if failed or not meta or meta.get("content_sig") != slot.get("sig"):
        issues.append("検索索引を確認できません。")
    elif meta.get("doc_count") != indices.count(world):
        issues.append("索引の断片数が一致しません。")
    else:
        ec = embed_config.cfg(probe=False, index_dim=meta.get("dim"))
        if not ec or not es_publish.embed_feature_matches(ec, meta):
            issues.append("埋め込みモデル・次元・接続先を確認してください。")
    env = world_neo4j._env()
    marks = source_guard._marks_value(world)
    graph_issue = world_neo4j_meta.check_graph_counts(world, env["uri"], env["user"], env["pw"], marks)
    if graph_issue:
        issues.append("グラフの構築状態を確認してください。")
    return issues, graph_issue == "era_mismatch"


def inspect_slot(world, slot):
    cfg = slot["settings"]
    metrics = slot.get("metrics", {})
    info = {k: cfg.get(k) for k in ("provider", "model", "dimensions")}
    info.update(documents=0, errors=0, missing=metrics.get("vectors_missing", 0),
                reused=metrics.get("reused", 0), embedded=metrics.get("embedded", 0),
                details={}, blocked=[], status=slot["status"], bytes=0, cache_bytes=0)
    try:
        if slot["slot"] == "B":
            storage.check_schema(world)
        with binding.select(world, slot):
            row = store.get_world(world) or {}
            failures = failed_docs.summarize_failed_docs(world, 50)
            info.update(documents=row.get("last_doc_count") or 0, errors=failures["total"],
                        details={"読み取り失敗": failures["head"], "処理": slot.get("action", "既存データ")})
            info["bytes"], info["cache_bytes"] = _size(world)
            if slot["status"] == "ready":
                info["blocked"], info["graph_format_mismatch"] = _integrity(world, slot, row)
                count = missing_vectors.count_missing_vectors(world)
                if count is None:
                    info["blocked"].append("ベクトル未作成件数を確認できません。")
                else:
                    info["missing"] = count
    except Exception:
        info["blocked"] = ["検索基盤との接続または整合性を確認できません。"]
    return info


def _check_disks(world, slot, derived, cached, temporary, need, free):
    with binding.select(world, slot):
        paths = [(worlds.derived_dir(world), derived, False), (worlds.semantic_dir(world), cached, True),
                 (Path(tempfile.gettempdir()), temporary, False)]
    groups = {}
    for path, size, is_cache in paths:
        fs = disk_estimate.fs_of(path)
        if fs.key is None:
            raise HTTPException(503, "構築先の空き容量を確認できません。")
        available, growth, reserve = groups.get(fs.key, (fs.free, 0, False))
        groups[fs.key] = min(available, fs.free), growth + size, reserve or is_cache
    es = disk_estimate.local_es_filesystem()
    if es:
        free = min(es.free, free)
    if free < need:
        raise HTTPException(507, "検索索引の空き容量が不足しています。")
    uncertain = False
    for key, (available, growth, reserve) in groups.items():
        required = growth + (es_publish.MIN_FREE_BYTES if reserve else 0)
        if available < required:
            raise HTTPException(507, "派生物・埋め込み・一時領域の空き容量が不足しています。")
        if min(available, free) < need + growth:
            if es and es.key == key:
                raise HTTPException(507, "同じディスク上の検索索引と構築用データの空き容量が不足しています。")
            if not es:
                uncertain = True
    if uncertain:
        raise HTTPException(503, "検索索引と構築先が同じディスクか確認できず、同じ場合は容量が不足します。")


def check_index_space(world, live, slot, items=None):
    with binding.select(world, live):
        current = indices.store_bytes(world)
        derived, cached = _local_sizes(world)
    with binding.select(world, slot):
        existing = indices.store_bytes(world)
    free = indices._es_free_bytes()
    if current is None or existing is None or free is None:
        raise HTTPException(503, "検索索引の容量と空きを確認できません。")
    old_dim = live["settings"].get("dimensions")
    new_dim = slot["settings"]["dimensions"]
    scale = max(1, new_dim / old_dim) if old_dim else 1
    estimate = disk_estimate.manifest_needs(items or {}, new_dim)
    need = max(es_publish.space_need(max(existing, int(current * scale))),
               es_publish.space_need(0, estimate["es"]))
    if free < need:
        raise HTTPException(507, f"検索索引の空き容量が約{(need - free) / 2**30:.2f} GB 不足しています。")
    _check_disks(world, slot, max(derived, estimate["derived"]), max(int(cached * scale), estimate["embed"]),
                 estimate["tmp"], need, free)


def preflight(world, slot, actor, live, items):
    # 公開中の B の差分の取り込みは、これまでどおり止めない
    if slot["slot"] == "B" and live["slot"] != "B":
        missing = storage.missing_ocr_columns(world)
        if missing:
            raise HTTPException(409, "待機側の OCR の台帳が古い形式のため構築できません。データベースの移行が必要です。"
                                     f"足りない列: {', '.join(missing)}")
    with binding.select(world, slot):
        ec = embed_config.cfg()
        if not ec or not ec.get("dim"):
            raise HTTPException(409, "埋め込みモデルを使用できません。接続先を確認してください。")
        slot["settings"]["dimensions"] = ec["dim"]
    check_index_space(world, live, slot, items)
    verify_target(world, slot, actor, False)  # これから作るので、前の索引とは照合しない


def _prepare_ocr(world, slot):
    """待機側で、公開中の側の OCR の結果を使い回せるようにし、切り替え後に進める展開を積む。`slot` を選んだ中で呼ぶ。

    待機側の構築では `full_run` が展開を積まない。ここで積まないと、切り替えた後に OCR の記録が 1 件もできない。
    """
    from sherpa.ingest import derived_generation, ocr_engine
    from sherpa.ingest.derived import ocr_routes
    from sherpa.ingest.runs import ocr_catchup
    from sherpa.store import ocr_standby

    from . import state

    live = (state.read(world) or {}).get("live")
    if not live or live["slot"] == slot["slot"]:
        raise HTTPException(409, "公開中の検索データを確認できないため、OCR の結果を引き継げません。")
    storage.carry_ocr_results(world, live, slot)
    if not ocr_routes.ocr_enabled():
        return
    sig = (store.get_world(world) or {}).get("last_sig")
    # 作り直しでは同じ署名の展開が済んでいることがあるので、必ず先頭から積む。
    # 振り分けの版の印は書かない（振り分けの作成に失敗した文書があれば、次の取り込みに積み直させる）
    accepted = False
    if sig:
        with binding.exclusive(world, slot["slot"]):    # 構築の操作が既に取っていれば、取り直さない
            ocr_standby.rewind_idle_refresh_run(
                world, derived_generation.generation_id_for(sig), ocr_engine.profile_hash())
            accepted = ocr_catchup._enqueue_ocr_refresh(world, sig, force=True)
    if not accepted:
        raise HTTPException(409, "OCR の展開を受け付けられませんでした。もう一度構築してください。")


def build(world, slot, action, actor):
    from sherpa.ingest.runs import full_run

    if slot["slot"] == "B":
        storage.prepare(world)
        storage.check_schema(world)
    slot["action"] = action
    with binding.select(world, slot):
        result = full_run.run(world, created_by=actor, op="refresh")
        if not result.get("status", "").startswith("auto_published"):
            raise HTTPException(409, "構築が完了しませんでした。処理状況を確認してください。")
        metrics = ((result.get("run") or {}).get("extraction_snapshot") or {}).get("es") or {}
        slot["metrics"] = {k: metrics.get(k) or 0 for k in ("embedded", "reused", "vectors_missing")}
        if metrics.get("error"):
            raise HTTPException(409, "検索索引の作成に失敗しました。")
        if slot.get("status") == "building":     # `full_run` が展開を積まない条件と同じ
            _prepare_ocr(world, slot)


def delete(world, slot):
    with binding.select(world, slot):
        storage.discard(world)


def search(world, slot, query):
    from sherpa.es import search as lookup

    with binding.bind(world, slot):
        rows, reason = lookup.search(world, query, scope_paths=scope_sel.ALL)
        if reason:
            raise HTTPException(503, "検索を完了できませんでした。索引と埋め込み先を確認してください。")
        return [{"path": r["doc_id"], "text": (r.get("text") or "")[:500], "line": r.get("line")}
                for r in rows]


def verify_target(world, slot, actor, built=True):
    """埋め込み先の応答を確かめる。`built` なら、Infinity のモデルが索引を作ったときと同じかも照合する。"""
    from sherpa import embeddings
    from sherpa.es import embed_keep

    with binding.select(world, slot):
        cfg = embed_config.cfg(probe=False, index_dim=slot["settings"]["dimensions"])
        check = bool(built and cfg and cfg["provider"] == "infinity")
        texts, ec = embed_keep.with_refs("接続確認", cfg) if check else (["接続確認"], cfg)
        vectors = cfg and embeddings.embed(texts, ec, user_id=actor, world=world, deadline_s=12)
        if not vectors or len(vectors[0]) != cfg["dim"]:
            raise HTTPException(409, "切り替え先の埋め込みモデルの応答を確認できません。")
        if check:
            meta, _failed = indices._index_meta_read(world)
            if not embed_keep.refs_match((meta or {}).get("embed_refs"), vectors[1:]):
                raise HTTPException(409, "切り替え先の埋め込みモデルが、検索データの作成時と同じか確認できません。検索データを作り直してください。")
