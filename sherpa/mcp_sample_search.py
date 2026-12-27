"""確認専用の索引に見本を1件だけ入れ、MCP の検索結果と照合する。"""
import base64
import re

from . import connectivity_tools as tools
from . import embeddings, mcp_context, store
from .es import base, build, embed_keep, indices
from .publication import models


def prepare_embed(env, paid):
    env[mcp_context.CHECK_PAID_ENV] = "1" if paid else "0"
    system = store.get_system_settings(connect_timeout=2, statement_timeout_ms=2000)
    assigned = models.assigned_infinity(system)
    if assigned:
        ec = models.configured({"settings": assigned}, system, None, probe=False, index_dim=None)
        if not ec:
            raise tools._Ng("次回の取り込み用に割り当てた Infinity の設定を確認してください。")
    else:
        ec = tools.resolve_embed(system, probe=False).cfg
    if ec["provider"] == "openai" and not paid:
        raise tools._Skip("有料のため流していない", paid=True)
    env[mcp_context.CHECK_EMBED_ENV] = mcp_context.check_embed_id(ec)
    return ec


def _vector(world, text, ec):
    infinity = ec["provider"] == "infinity"
    texts, cfg = embed_keep.with_refs(text, ec) if infinity else ([text], ec)
    if ec.get("dim") is None:
        vectors, _ = embeddings.reach_with_failure(texts, cfg, deadline_s=tools.CALL_TIMEOUT_S)
    else:
        vectors = embeddings.embed(texts, cfg, deadline_s=tools.CALL_TIMEOUT_S)
    if not vectors or len(vectors) != len(texts):
        raise tools._Ng("見本の埋め込みを作成できませんでした。")
    value = embeddings.vector_to_es_bytes(vectors[0])
    if not value:
        raise tools._Ng("見本の埋め込みの値が正しくありません。")
    refs = None
    if infinity:
        raw = b"".join(embeddings.quantize_vector(embeddings.to_vector(v)).tobytes() for v in vectors[1:])
        refs = base64.b64encode(raw).decode()
    meta = build._index_meta_for(world, {**ec, "dim": len(value)}, True, refs)
    return value, meta


def check(session, world, sample, ec):
    if not re.fullmatch(r"mcpcheck[0-9a-f]{32}", world):
        raise tools._Ng("確認専用の資料フォルダを指定してください。")
    if "es_search" not in session.tools:
        raise tools._Ng("MCP の一覧に es_search がありません。")
    name, _, text = sample
    doc = {"doc_id": name, "text": text, "line": 2, "ext": ".md"}
    meta = {}
    if ec:
        doc["embedding"], meta = _vector(world, text, ec)
    path = "/" + base.physical_index(world)
    meta["sample_world"] = world
    mapping = indices._mapping(meta.get("dim"), "kuromoji", meta)
    try:
        created = base._req("PUT", path, mapping, timeout=10)
    except Exception as exc:
        existing, failed = indices._index_meta_read(world, path[1:], timeout=5)
        if failed:
            raise tools._Ng("確認用索引の作成に失敗し、残っていないか確認できませんでした。") from exc
        if (existing or {}).get("sample_world") == world:
            _remove(path)
        raise tools._Ng("検索の確認用索引を作成できませんでした。") from exc
    try:
        if not created.get("acknowledged"):
            raise tools._Ng("確認用索引の作成を確認できませんでした。")
        base._req("PUT", path + "/_doc/sample?refresh=true", doc, timeout=10)
        mode = "vector" if ec else "keyword"
        got = tools._search_call(session, "es_search", {"query": "出荷日", "mode": mode})
        if ec:
            session.stages[-1]["label"] = "意味検索"
        tools._search_result(session, "es_search")
        if session.stages[-1]["status"] != "ok":
            raise tools._Incomplete(session.stages[-1]["detail"])
        if got.body.get("mode_used") != mode:
            raise tools._Incomplete("指定した方式での検索を確認できませんでした。")
        hits = got.body["hits"]
        if not any(h.get("doc_id") == name and "翌日に通知" in h.get("text", "") for h in hits):
            raise tools._Ng("検索結果に見本の本文がありません。")
    finally:
        _remove(path)


def _remove(path):
    try:
        removed = base._req("DELETE", path, timeout=10)
        if not removed.get("acknowledged"):
            raise ValueError
    except Exception as exc:
        raise tools._Ng("確認用索引の削除を確認できませんでした。") from exc
