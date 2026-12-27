"""MCP の道具で、人向け MD を探し、当たりの前後を同じ人向け MD から読める。既定の rag 優先・OCR・範囲・秘匿・除外・上限は変わらない。"""
from __future__ import annotations

import copy
import json
import uuid

import pytest

from sherpa import agentic_search, grep_ocr, grep_tool, mcp_same_call, mcp_server, rg_search, store, worlds
from sherpa.grep_roots import HUMAN_ROOT, VerifiedRag
from sherpa.ingest import ocr_text
from sherpa.parts.read.kb_tools import base, doc_paths
from sherpa.tool_dispatch import run_tool

DOC = "d/手順.docx"
FIGURE = "d/図.xlsx"
HUMAN_MD = "# 手順\n\n## 画面\n人の前の行\nHUMANWORD COMMON\n人の次の行\n"
RAG_MD = "## 検索用\nragの前の行\nRAGWORD COMMON\nragの次の行\nragの5行目\nragの6行目\n"
VIEW_TOOLS = ("ripgrep_search", "read_around", "read_doc")

needs_rg = pytest.mark.skipif(rg_search.find_rg() is None, reason="rg が無い")


@pytest.fixture
def world(monkeypatch, tmp_path):
    name = "mcpview" + uuid.uuid4().hex[:8]
    (tmp_path / "kb" / name).mkdir(parents=True)
    monkeypatch.setenv("SHERPA_KB_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("SHERPA_MCP_PATH_RULES", "")
    for env in ("SHERPA_USE_FIXTURES", "SHERPA_MCP_WORLD", "SHERPA_MCP_WORLD_ROOT", "SHERPA_MCP_CALL_LOG_DIR"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(store, "get_world", lambda world_id: None)
    monkeypatch.setattr(store, "get_world_root", lambda world_id: None)
    monkeypatch.setattr(grep_ocr, "pending_count", lambda *a, **k: None)
    monkeypatch.setattr(mcp_server, "_world", lambda: name)
    monkeypatch.setattr(mcp_server, "_scope", lambda: ["d"])
    monkeypatch.setattr(mcp_server, "_layer", lambda: None)
    # 既定の文脈は試験をまたいで残るため、同じ呼び出しの短い返しに差し替えさせない
    monkeypatch.setattr(mcp_same_call, "check", lambda *a, **k: None)
    _human(name, DOC, HUMAN_MD)
    _rag(name, DOC, RAG_MD)
    return name


def _write(path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _human(world: str, rel: str, body: str) -> None:
    _write(worlds.derived_md_dir(world) / (rel + ".md"), body)


def _rag(world: str, rel: str, body: str) -> None:
    _write(worlds.derived_rag_dir(world) / (rel + ".rag.md"), body)


def _ocr(world: str, rel: str, line: str) -> None:
    sha, image = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    route = {"route_input_id": "r1", "input_kind": "asset", "asset_sha256": image, "asset_rel_path": "img1.png",
             "document_kind": None, "location": {"sheet": "手順", "cell_range": "C3:E9"}}
    payload = {"inputs": [{"asset_sha256": image}], "observations": [{"text": line, "searchable": True}]}
    ocr_text.write(ocr_text.tree_dir(worlds.observation_dir(world)), rel, ocr_text.render(
        rel, source_content_hash=sha, published_hash=sha, engine_profile_hash=sha,
        rows=[{"route_input": route, "result_payload": payload}]))


def _call(name: str, **args) -> tuple[dict, bool]:
    """MCP の入口から道具を呼び、`(本文, isError)` を返す。"""
    resp = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                              "params": {"name": name, "arguments": args}})
    result = resp["result"]
    return json.loads(result["content"][0]["text"]), result["isError"]


def _ok(name: str, **args) -> dict:
    body, is_error = _call(name, **args)
    assert not is_error, body
    return body


def _found(query: str, **args) -> list:
    return [h["doc_id"] for h in _ok("ripgrep_search", query=query, **args)["hits"]]


def test_only_the_three_tools_offer_the_view_and_shared_schema_is_untouched(world, monkeypatch):
    shared = copy.deepcopy(agentic_search._PARAMS_SEARCH)
    schemas = {d["name"]: d["inputSchema"] for d in mcp_server._tool_defs_raw(with_es=True)}
    assert {n for n, s in schemas.items() if "derived_view" in s.get("properties", {})} == set(VIEW_TOOLS)
    for name in VIEW_TOOLS:
        assert schemas[name]["properties"]["derived_view"]["enum"] == ["rag", "human"]
        assert "derived_view" not in schemas[name].get("required", [])
    assert agentic_search._PARAMS_SEARCH == shared and "derived_view" not in shared["properties"]

    monkeypatch.setattr(mcp_server, "_layer", lambda: "code")
    body, is_error = _call("ripgrep_search", query="HUMANWORD", derived_view="human")
    assert is_error and body["error"] == "unknown_argument"


@needs_rg
def test_each_view_finds_only_its_own_word(world):
    assert _found("RAGWORD") == _found("RAGWORD", derived_view="rag") == [DOC]
    assert _found("HUMANWORD") == _found("HUMANWORD", derived_view="rag") == []
    assert _found("HUMANWORD", derived_view="human") == [DOC]
    assert _found("RAGWORD", derived_view="human") == []


@needs_rg
def test_human_hit_leads_to_its_own_neighbourhood(world):
    found = _ok("ripgrep_search", query="HUMANWORD", derived_view="human")
    hit, = found["hits"]
    assert found["derived_view"] == hit["source"] == "human"
    assert (hit["doc_id"], hit["line"]) == (DOC, 5)

    around = _ok("read_around", doc_id=DOC, line=hit["line"], window=1, derived_view="human")
    assert around["text"] == "4: 人の前の行\n5: HUMANWORD COMMON\n6: 人の次の行"
    page = _ok("read_doc", doc_id=DOC, start_line=hit["line"], derived_view="human")
    assert page["text"].startswith("5: HUMANWORD COMMON") and page["total_lines"] == 6
    assert around["derived_view"] == page["derived_view"] == "human"
    assert around["doc_id"] == page["doc_id"] == DOC


@needs_rg
def test_default_still_searches_and_reads_the_rag_text(world):
    found = _ok("ripgrep_search", query="COMMON")
    hit, = found["hits"]
    assert "RAGWORD" in hit["text"] and "source" not in hit and "derived_view" not in found
    for body in (_ok("read_around", doc_id=DOC, line=hit["line"], window=1),
                 _ok("read_doc", doc_id=DOC, start_line=hit["line"])):
        assert "RAGWORD" in body["text"] and "HUMANWORD" not in body["text"]
        assert "derived_view" not in body


@needs_rg
@pytest.mark.parametrize("view", ["rag", "human"])
def test_ocr_hits_stay_separate_and_readable_in_both_views(world, view):
    _ocr(world, FIGURE, "COMMON 画像の文字")
    hits = _ok("ripgrep_search", query="COMMON", derived_view=view)["hits"]
    assert [h["doc_id"] for h in hits] == [DOC, FIGURE]
    assert hits[1]["source"] == "ocr" and hits[1]["ocr"]["read_doc_id"] == FIGURE + ".ocr.md"
    result, docs, _cites, _cards = run_tool(
        "read_around", {"doc_id": hits[1]["ocr"]["read_doc_id"], "line": hits[1]["line"], "derived_view": view},
        world, ["d"])
    assert "COMMON 画像の文字" in result["text"] and docs == {FIGURE}


@pytest.mark.parametrize("name,args", [
    ("ripgrep_search", {"query": "COMMON"}), ("read_around", {"doc_id": DOC, "line": 5}), ("read_doc", {"doc_id": DOC})])
@pytest.mark.parametrize("view", ["both", "HUMAN", "", 1, False, ["human"]])
def test_unknown_view_is_rejected_without_returning_text(world, name, args, view):
    body, is_error = _call(name, **args, derived_view=view)
    assert is_error and "derived_view" in body["error"]
    assert not body.get("hits") and "text" not in body


@pytest.mark.parametrize("name,args", [("es_search", {"query": "COMMON"}), ("doc_outline", {"doc_id": DOC})])
def test_tools_without_the_view_refuse_the_argument(world, name, args):
    body, is_error = _call(name, **args, derived_view="human")
    assert is_error and body["error"] == "unknown_argument"


@needs_rg
def test_human_search_never_leaves_the_scope(world):
    _human(world, "other/別.docx", "HUMANWORD\n")
    assert _found("HUMANWORD", derived_view="human") == [DOC]
    body, is_error = _call("ripgrep_search", query="HUMANWORD", derived_view="human", path_prefix="other")
    assert is_error and body["hits"] == []


@pytest.mark.parametrize("tool", ["read_around", "read_doc"])
def test_human_read_refuses_what_the_search_would_not_return(world, monkeypatch, tool):
    md = worlds.derived_md_dir(world)
    for rel in ("other/別.docx", "d/credentials.docx", "d/外す/除外.docx", "d/偽.docx.rag"):
        _human(world, rel, "SECRETWORD\n")
    (md / "d" / "リンク.docx.md").symlink_to(md / "other" / "別.docx.md")
    (md / "d" / "dir").symlink_to(md / "other", target_is_directory=True)
    monkeypatch.setenv("SHERPA_MCP_PATH_RULES", json.dumps({world: [{"path": "d/外す", "kind": "exclude"}]}))
    for doc_id in ("other/別.docx", "d/../other/別.docx", "/d/手順.docx", "d//手順.docx", "d/credentials.docx",
                   "d/外す/除外.docx", "d/偽.docx.rag", "d/リンク.docx", "d/dir/別.docx", DOC + ".md"):
        body, is_error = _call(tool, doc_id=doc_id, derived_view="human")
        assert is_error, (doc_id, body)
        assert "SECRETWORD" not in json.dumps(body, ensure_ascii=False)


def test_human_read_does_not_fall_back_to_the_rag_text(world):
    _rag(world, "d/片方.docx", "RAGONLY\n")
    body, is_error = _call("read_around", doc_id="d/片方.docx", line=1, derived_view="human")
    assert is_error and "RAGONLY" not in json.dumps(body, ensure_ascii=False)


def test_human_read_keeps_the_layer(world):
    result, docs, _cites, _cards = run_tool("read_doc", {"doc_id": DOC, "derived_view": "human"}, world, ["d"], layer="code")
    assert result["error"] and docs == set()


def test_human_read_opens_only_verified_documents(world, monkeypatch):
    _human(world, "d/古い.docx", "STALEWORD\n")
    spec = [(worlds.derived_md_dir(world), HUMAN_ROOT)]
    verified = VerifiedRag(worlds.derived_rag_dir(world), frozenset({DOC}))
    monkeypatch.setattr(grep_tool, "_prepare_roots", lambda *a, **k: (spec, None, verified))
    f, err = doc_paths._open_doc_stream(world, DOC, ["d"], None, human=True)
    with f:
        assert err is None and "HUMANWORD" in f.read().decode("utf-8")
    f, err = doc_paths._open_doc_stream(world, "d/古い.docx", ["d"], None, human=True)
    assert f is None and err["error"]


@needs_rg
def test_human_view_keeps_paging(world):
    for i in range(3):
        _human(world, f"d/x{i}.docx", "PAGED\n")
    seen, offset = [], 0
    while offset is not None:
        page, _docs, _cites, _cards = run_tool(
            "ripgrep_search", {"query": "PAGED", "offset": offset, "derived_view": "human"}, world, ["d"], max_hits=1)
        seen += [h["doc_id"] for h in page["hits"]]
        assert len(page["hits"]) <= 1 and len(seen) <= 3
        offset = page.get("next_offset")
    assert seen == ["d/x0.docx", "d/x1.docx", "d/x2.docx"]


def test_human_view_keeps_the_byte_budget_and_continues_in_the_same_text(world):
    _human(world, "d/長い.docx", "".join(f"人{i:03d} " + "あ" * 40 + "\n" for i in range(1, 61)))
    args = {"doc_id": "d/長い.docx", "derived_view": "human"}
    cut, _docs, _cites, _cards = run_tool("read_around", {**args, "line": 1, "window": 50}, world, ["d"],
                                          tool_result_max_bytes=1500)
    assert cut["text_truncated"] and base._result_byte_size(cut) <= 1500
    start = cut["next_line"]
    rest, _docs, _cites, _cards = run_tool("read_doc", {**args, "start_line": start}, world, ["d"])
    assert rest["text"].startswith(f"{start}: 人{start:03d} ")


LONG = "d/長い.docx"


def _long_line(label: str, i: int) -> str:
    return f"{label}{i:03d} " + label * 40


@pytest.fixture
def long_doc(world, monkeypatch):
    """1 回では返し切れない資料。人向け MD と rag.md は同じ行番号でも本文が違う。"""
    for write, label in ((_human, "人"), (_rag, "索")):
        write(world, LONG, "".join(_long_line(label, i) + "\n" for i in range(1, 61)))
    monkeypatch.delenv("SHERPA_MCP_READER_BUDGET_BYTES", raising=False)
    monkeypatch.setenv("SHERPA_MCP_TOOL_BUDGET_BYTES", "1500")
    # ヒントの道具の名前を、そのまま tools/call に渡せる形にする
    monkeypatch.setattr(mcp_server.tool_names, "mcp_prefixed", lambda: False)


@pytest.mark.parametrize("view_args,label,other", [
    ({"derived_view": "human"}, "人", "索"), ({"derived_view": "rag"}, "索", "人"), ({}, "索", "人")])
def test_read_around_hint_continues_in_the_same_view(long_doc, view_args, label, other):
    cut = _ok("read_around", doc_id=LONG, line=1, window=50, **view_args)
    assert cut["text_truncated"] and label in cut["text"] and other not in cut["text"]
    hint, start, char = cut["continue_with"], cut["next_line"], cut.get("next_char")
    assert hint == {"tool": "read_doc", "arguments": {
        "doc_id": LONG, "start_line": start, **({"start_char": char} if char is not None else {}), **view_args}}

    rest = _ok(hint["tool"], **hint["arguments"])
    assert rest["text"].startswith(f"{start}: {_long_line(label, start)[char or 0:]}\n")
    assert other not in rest["text"]
    assert rest.get("derived_view") == ("human" if label == "人" else None)


def test_human_hint_is_checked_against_the_current_scope(world, long_doc, monkeypatch):
    hint = _ok("read_around", doc_id=LONG, line=1, window=50, derived_view="human")["continue_with"]
    _human(world, "other/別.docx", "OTHERWORD\n")
    monkeypatch.setattr(mcp_server, "_scope", lambda: ["other"])
    body, is_error = _call(hint["tool"], **hint["arguments"])
    assert is_error and "text" not in body
    assert "人0" not in json.dumps(body, ensure_ascii=False)
