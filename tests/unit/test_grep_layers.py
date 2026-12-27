"""人向け MD と検索用 rag.md が両方ある原本で、それぞれに固有の語を探せる。既定の rag 優先・範囲・秘匿・除外・期限は変わらない。"""
from __future__ import annotations

import json
import time
import uuid

import pytest

from sherpa import grep_tool as G
from sherpa import rg_search, scope_sel, store, worlds
from sherpa import tool_dispatch as TD
from sherpa.grep_roots import HUMAN_ROOT, VerifiedRag
from sherpa.ingest import ocr_text

DOC = "d/手順.docx"
HUMAN_MD = "# 手順\n\n## 画面\n前の行\nHUMANWORD COMMON\n次の行\n"
RAG_MD = "## 検索用\n直前の文\nRAGWORD COMMON\n直後の文\n"

ENGINES = [
    pytest.param("auto", marks=pytest.mark.skipif(rg_search.find_rg() is None, reason="rg が無い")),
    "python",
]


@pytest.fixture
def world(monkeypatch, tmp_path):
    name = "greplayer" + uuid.uuid4().hex[:8]
    (tmp_path / "kb" / name).mkdir(parents=True)
    monkeypatch.setenv("SHERPA_KB_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("SHERPA_MCP_PATH_RULES", "")
    for env in ("SHERPA_USE_FIXTURES", "SHERPA_MCP_WORLD", "SHERPA_MCP_WORLD_ROOT"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(store, "get_world", lambda world_id: None)
    monkeypatch.setattr(store, "get_world_root", lambda world_id: None)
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


def _docs(query: str, world: str, **kw) -> list:
    kw.setdefault("scope_paths", scope_sel.ALL)
    return [h["doc_id"] for h in G.grep_search(query, world, **kw)]


@pytest.mark.parametrize("engine", ENGINES)
def test_each_view_finds_its_own_word_and_never_doubles_the_document(world, engine):
    # 既定 → 人向けの順に探し、候補の保存や省略の計画が人向けの検索へ漏れないことも見る
    assert _docs("RAGWORD", world, engine=engine) == [DOC]
    assert _docs("HUMANWORD", world, engine=engine) == []
    assert _docs("HUMANWORD", world, engine=engine, derived_view="human") == [DOC]
    assert _docs("RAGWORD", world, engine=engine, derived_view="human") == []

    default, = G.grep_search("COMMON", world, scope_paths=scope_sel.ALL, engine=engine)
    human, = G.grep_search("COMMON", world, scope_paths=scope_sel.ALL, engine=engine, derived_view="human")
    assert "RAGWORD" in default["text"] and "source" not in default
    assert "HUMANWORD" in human["text"] and human["source"] == "human"


def test_human_hit_carries_the_origin_and_its_surrounding_lines(world):
    hit, = G.grep_search("HUMANWORD", world, scope_paths=scope_sel.ALL, engine="python", derived_view="human")
    assert (hit["doc_id"], hit["ext"], hit["line"], hit["span"], hit["char"]) == (DOC, ".docx", 5, [3, 6], 0)
    assert hit["text"] == "## 画面\n前の行\nHUMANWORD COMMON\n次の行"


@pytest.mark.parametrize("engine", ENGINES)
def test_human_view_pages_without_mixing_with_the_default_view(world, engine):
    for i in range(3):
        _human(world, f"d/x{i}.docx", "PAGED\n")
        _rag(world, f"d/x{i}.docx", "PAGED\n")
    default = [_docs("PAGED", world, engine=engine, max_hits=1, offset=i) for i in range(4)]
    human = [_docs("PAGED", world, engine=engine, max_hits=1, offset=i, derived_view="human") for i in range(4)]
    assert default == human == [["d/x0.docx"], ["d/x1.docx"], ["d/x2.docx"], []]
    hit, = G.grep_search("PAGED", world, scope_paths=scope_sel.ALL, engine=engine, max_hits=1, offset=1,
                         derived_view="human")
    assert hit["source"] == "human"


@pytest.mark.parametrize("engine", ENGINES)
def test_human_view_obeys_scope_sensitive_names_and_exclusion(world, monkeypatch, engine):
    for rel in ("other/別.docx", "d/credentials.docx", "d/外す/除外.docx"):
        _human(world, rel, "HUMANWORD\n")
    monkeypatch.setenv("SHERPA_MCP_PATH_RULES", json.dumps({world: [{"path": "d/外す", "kind": "exclude"}]}))
    assert _docs("HUMANWORD", world, engine=engine, scope_paths=["d"], derived_view="human") == [DOC]
    assert _docs("HUMANWORD", world, engine=engine, scope_paths=[], derived_view="human") == []
    assert _docs("HUMANWORD", world, engine=engine, layer="code", derived_view="human") == []


@pytest.mark.parametrize("engine", ENGINES)
def test_human_view_cannot_be_widened_by_another_name(world, engine):
    md = worlds.derived_md_dir(world)
    _human(world, "closed/秘.docx", "ALIASWORD\n")
    _write(md / "open" / "偽.docx.rag.md", "ALIASWORD\n")
    (md / "open" / "リンク.docx.md").symlink_to(md / "closed" / "秘.docx.md")
    (md / "open" / "dir").symlink_to(md / "closed", target_is_directory=True)
    assert _docs("ALIASWORD", world, engine=engine, scope_paths=["open"], derived_view="human") == []
    assert _docs("HUMANWORD", world, engine=engine, scope_paths=[DOC + ".md"], derived_view="human") == []


def test_partially_verified_world_limits_the_human_view_to_verified_documents(tmp_path):
    root = tmp_path.resolve()
    md, rag = root / "md", root / "rag"
    for rel in ("ok.docx", "stale.docx"):
        _write(md / (rel + ".md"), "x\n")
        _write(rag / (rel + ".rag.md"), "x\n")
    verified = VerifiedRag(rag, frozenset({"ok.docx"}))

    def resolve(rel, mark):
        return G._resolve_entry(md / (rel + ".md"), md, mark, verified, scope_sel.ALL)

    assert resolve("ok.docx", HUMAN_ROOT) == "ok.docx"
    assert resolve("stale.docx", HUMAN_ROOT) is None
    assert resolve("ok.docx", True) is None


def test_human_view_keeps_the_deadline(world, monkeypatch):
    with pytest.raises(G.GrepDeadlineExceeded):
        _docs("HUMANWORD", world, derived_view="human", deadline=time.monotonic() - 1)
    monkeypatch.setattr(G, "_scan_entry", lambda p, rel, is_derived, ctx: ctx.check_deadline())
    ticks = iter([0.0] * 3)
    monkeypatch.setattr(G.time, "monotonic", lambda: next(ticks, 100.0))
    stats: dict = {}
    assert _docs("HUMANWORD", world, derived_view="human", deadline=50.0, engine="python", stats=stats,
                 partial_on_deadline=True) == []
    assert stats["deadline_exceeded"] is True


@pytest.mark.parametrize("engine", ENGINES)
def test_ocr_hits_stay_separate_in_both_views(world, engine):
    _ocr(world, "d/図.xlsx", "COMMON 画像の文字")
    for kw, body_source in (({}, None), ({"derived_view": "human"}, "human")):
        hits = G.grep_search("COMMON", world, scope_paths=scope_sel.ALL, engine=engine, ocr=True, **kw)
        assert [(h["doc_id"], h.get("source")) for h in hits] == [(DOC, body_source), ("d/図.xlsx", "ocr")]
        assert hits[1]["ocr"]["read_doc_id"] == "d/図.xlsx.ocr.md"


@pytest.mark.skipif(rg_search.find_rg() is None, reason="rg が無い")
def test_mcp_default_search_still_leads_to_the_rag_neighbourhood(world):
    found, docs, _cites, _cards = TD.run_tool("ripgrep_search", {"query": "RAGWORD"}, world, ["d"])
    hit, = found["hits"]
    assert hit["doc_id"] == DOC and docs == {DOC}
    around, _docs_read, _cites, _cards = TD.run_tool("read_around", {"doc_id": DOC, "line": hit["line"]}, world, ["d"])
    assert "直前の文" in around["text"] and "直後の文" in around["text"]


def test_unknown_view_and_explicit_roots_are_rejected(world, tmp_path):
    with pytest.raises(ValueError):
        _docs("COMMON", world, derived_view="both")
    with pytest.raises(ValueError):
        _docs("COMMON", world, derived_view="human", roots=[tmp_path])
