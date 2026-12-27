"""MCP と Elasticsearch の境界で、見本の一致と片付けを確かめる。"""
import re

import pytest
from test_connectivity_tools import fake

from sherpa import embeddings, mcp_context, ops_checks
from sherpa.es import base


@pytest.fixture
def requests(monkeypatch):
    calls = []

    def request(method, path, body=None, **kw):
        assert re.fullmatch(r"/sherpa-kb-mcpcheck[0-9a-f]{32}-[0-9a-f]{10}(/_doc/sample\?refresh=true)?", path)
        calls.append((method, path, body))
        return {"acknowledged": True}

    monkeypatch.setattr(base, "_req", request)
    return calls


def _run(cid="sample_es", paid=False):
    items = ops_checks.select_items(["mcp." + cid])
    assert items[0]["temporary_write"] and items[0]["may_charge"] == (cid == "sample_embed")
    row, = ops_checks.checked_rows("mcp", items, paid, "admin", {}, {})
    return row


@pytest.mark.parametrize("fault", [None, "wrong", "empty", "timeout", "degraded"])
def test_sample_search_cleanup(fake, requests, fault):
    hit = {"doc_id": "other" if fault == "wrong" else "sample.md", "text": "出荷日の翌日に通知します。"}
    body = {"mode_used": "keyword", "hits": [] if fault == "empty" else [hit]}
    if fault == "timeout":
        fake.cfg["mode"] = "hang"
    if fault == "degraded":
        body["degrade_reason"] = "es_unavailable"
    fake.cfg["results"]["es_search"] = {"body": body}
    assert _run()["status"] == ("ng" if fault else "ok")
    assert [method for method, *_ in requests] == ["PUT", "PUT", "DELETE"]
    assert requests[0][1] == requests[-1][1]


def test_no_charge_without_consent(fake, requests, monkeypatch):
    fake.cfg["embed"] = {"provider": "openai", "model": "sample", "dim": 4}
    monkeypatch.setattr(embeddings, "embed", lambda *a, **k: pytest.fail("unexpected transmission"))
    assert _run("sample_embed")["status"] == "skipped"
    assert not requests and not fake.opened


@pytest.mark.parametrize("reported", [{"mode_used": "keyword"}, {}])
def test_no_keyword_fallback_for_embedding(fake, requests, monkeypatch, reported):
    fake.cfg["embed"]["dim"] = 4
    monkeypatch.setattr(embeddings, "embed", lambda *a, **k: [[1., 0., 0., 0.]])
    fake.cfg["results"]["es_search"] = {"body": {**reported, "hits": [
        {"doc_id": "sample.md", "text": "出荷日の翌日に通知します。"}]}}
    assert _run("sample_embed")["status"] == "incomplete"
    assert fake.cfg["env"][mcp_context.CHECK_PAID_ENV] == "0"
    assert fake.cfg["calls"][0]["args"]["mode"] == "vector"
    assert requests[-1][0] == "DELETE"


def test_created_index_is_cleaned_after_lost_response(fake, monkeypatch):
    calls = []
    mapping = {}

    def request(method, path, body=None, **kwargs):
        calls.append(method)
        if method == "PUT":
            mapping[path[1:]] = body
            raise TimeoutError
        if method == "GET":
            return mapping
        return {"acknowledged": True}

    monkeypatch.setattr(base, "_req", request)
    assert _run()["status"] == "ng"
    assert calls == ["PUT", "GET", "DELETE"]


def test_assigned_infinity_used_for_new_index(fake, requests, monkeypatch):
    from sherpa import store
    from sherpa.es import embed_keep

    url = "http://localhost:7997"
    system = {"ollama_allowlist": ["localhost:7997"],
              "ai_registry": {url: {"kind": "infinity", "models": [{"name": "demo", "embed": True}]}},
              "ai_assignments": {"embed": {"connection": url, "model": "demo"}}}
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(store, "get_system_settings", lambda **kw: system)

    def send(texts, config, **kwargs):
        assert config["url"] == url and config["model"] == "demo"
        assert texts[1:] == list(embed_keep.REF_TEXTS)
        return [[1., 0., 0., 0.]] * len(texts), None

    monkeypatch.setattr(embeddings, "reach_with_failure", send)
    fake.cfg["results"]["es_search"] = {"body": {"mode_used": "vector", "hits": [
        {"doc_id": "sample.md", "text": "出荷日の翌日に通知します。"}]}}
    assert _run("sample_embed")["status"] == "ok"
    meta = requests[0][2]["mappings"]["_meta"]
    assert meta["embed_refs"] and meta["embed_provider"] == "infinity"
