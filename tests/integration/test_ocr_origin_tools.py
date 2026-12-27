"""OCR の当たりの出典から、MCP の道具の処理（`run_tool`）で原本のページと前後の文字まで辿れることを実 PG・ES・Neo4j で確かめる。

資料の合成・登録・OCR・後追いは `test_unattended_ocr` のものをそのまま使う。検索の範囲・重複・更新・削除の検収もそちらにある。
代替エンジンはつなぎ目だけを確かめる。実 PaddleOCR は `SYNTH_OCR_MODELS` があるときだけ動く。
"""
from __future__ import annotations

import pytest
from test_unattended_ocr import (  # paddle・site は fixture
    BOOK, OTHER_PLACES, PAGE_PLACE, SCAN, SCAN_PLACE, SHEET_PLACE,
    SubstituteEngine, fingerprints, indexed, paddle, plain, settle, site, text_path,
)

from sherpa import grep_ocr, grep_tool, image_input
from sherpa.es import search
from sherpa.parts.read.kb_tools.dispatch import run_tool

pytestmark = pytest.mark.slow

PLACES = [SCAN_PLACE, PAGE_PLACE, SHEET_PLACE, *OTHER_PLACES]
PDF_PLACES = [place for place in PLACES if place[2] is not None]


@pytest.fixture
def image_tools(monkeypatch):
    """原画像を開く道具は構成で止まるので、使える構成に固定する。"""
    monkeypatch.setattr(image_input, "mcp_image_input", lambda: True)


def scope_of(rel):
    return [rel.split("/")[0]]


def call(site, name, args, rel):
    """道具を実行して結果を返す。読んだ資料として原本が記録されることも確かめる。"""
    result, docs, _cites, _cards = run_tool(name, args, site.world, scope_of(rel))
    assert not result.get("error"), (name, args, result)
    assert docs == {rel}, (name, args, docs)
    return result


def observed_line(site, word, rel):
    """OCR の Markdown で `word` を読んだ行の (行番号, 文字)。実エンジンは語の途中に空白を入れることがあるので、検索語は読めた行から取る。"""
    lines = text_path(site.world, rel).read_text(encoding="utf-8").splitlines()
    found = [(no, text.strip()) for no, text in enumerate(lines, start=1)
             if word in plain(text) and not text.lstrip().startswith("#")]
    assert found, (word, rel, lines)
    return found[0]


def check_index_hit_to_page(site, word, rel, page):
    """索引の当たり → 出典のページ → そのページの文字。成功の結果は、道具が現在の原本のハッシュを照合した後にだけ返る。"""
    with site.published():
        hits, reason = search.search(site.world, word, scope_paths=scope_of(rel))
        assert reason is None and hits
        row, = [row for row in indexed(site.world, word) if row["chunk_id"] == hits[0]["chunk_id"]]
        assert (row["doc_id"], row["locator"]["page"]) == (rel, page)

        result = call(site, "pdf_page_ocr", {"doc_id": row["doc_id"], "page": row["locator"]["page"]}, rel)
    assert (result["doc_id"], result["page"]) == (rel, page)
    assert result["inputs"]["done"] == result["inputs"]["total"] > 0
    assert word in plain(result["text"])
    others = {other for other, _, _ in PLACES} - {word}
    assert all(other not in plain(result["text"]) for other in others)      # 隣のページの文字を混ぜない


def check_markdown_hit_to_origin(site, word, rel, page):
    """OCR の Markdown のキーワード検索の当たり → 前後の文字。PDF は原本のページの画像も開く。"""
    line, query = observed_line(site, word, rel)
    with site.published():
        hits = grep_tool.grep_search(query, site.world, scope_paths=scope_of(rel), ocr=True)
        hit, = [hit for hit in hits if hit.get("source") == "ocr"]
        assert (hit["doc_id"], hit["line"]) == (rel, line)
        assert word in plain(hit["text"])
        source = hit["ocr"]
        assert source["image_id"] and source["image_sha256"] and source["places"]
        assert source["read_doc_id"] == grep_ocr.read_doc_id(rel)

        around = call(site, "read_around", {"doc_id": source["read_doc_id"], "line": hit["line"], "window": 1}, rel)
        assert f"{line}: " in around["text"] and word in plain(around["text"])
        if page is not None:
            opened = dict(source["open"])
            assert opened == {"tool": "pdf_page_image", "doc_id": rel, "page": page}
            call(site, opened.pop("tool"), opened, rel)


def check_neighbour_page_in_reach(site):
    """1 ページ目の当たりの前後を広げると、同じ原本の隣のページの文字まで続けて読める。"""
    line, _ = observed_line(site, SCAN_PLACE[0], SCAN)
    doc_id = grep_ocr.read_doc_id(SCAN)
    with site.published():
        around = call(site, "read_around", {"doc_id": doc_id, "line": line, "window": 200}, SCAN)
        whole = call(site, "read_doc", {"doc_id": doc_id}, SCAN)
    for result in (around, whole):
        assert all(word in plain(result["text"]) for word, _, _ in (SCAN_PLACE, PAGE_PLACE))


def check_body_search_unchanged(site):
    """OCR の木を足しても、変換した本文の当たりは変わらない。"""
    with site.published():
        body = grep_tool.grep_search("送風機", site.world, scope_paths=scope_of(BOOK))
        both = grep_tool.grep_search("送風機", site.world, scope_paths=scope_of(BOOK), ocr=True)
    assert BOOK in {hit["doc_id"] for hit in body}
    assert [hit for hit in both if hit.get("source") != "ocr"] == body


def check_origins_reachable(site, engine):
    originals = fingerprints(site.root)
    settle(site, engine, PLACES)
    for place in PDF_PLACES:
        check_index_hit_to_page(site, *place)
    for place in PLACES:
        check_markdown_hit_to_origin(site, *place)
    check_neighbour_page_in_reach(site)
    check_body_search_unchanged(site)
    assert fingerprints(site.root) == originals


def test_ocr_hits_lead_to_origin_pages(site, image_tools):
    check_origins_reachable(site, SubstituteEngine())


def test_real_paddle_hits_lead_to_origin_pages(paddle, site, image_tools):  # 未指定なら登録の前に skip する
    check_origins_reachable(site, paddle)
