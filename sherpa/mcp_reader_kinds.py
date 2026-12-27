"""資料の種類（拡張子）と、原本の読取の道具の対応（`mcp_server._absent_kind_tools` が使う）。
設計: docs/design/codex.md「MCP の道具」
"""
from __future__ import annotations

# 資料の種類（拡張子）ごとの原本の読取の道具。範囲にその種類の資料が確かに無いターンでは公開しない。
_KIND_TOOLS = {
    (".xlsx", ".xlsm", ".xls"): ("xlsx_sheets", "xlsx_range"),
    (".docx", ".doc"): ("docx_paragraphs",),
    (".pptx", ".ppt"): ("pptx_slides",),
    (".pdf",): ("pdf_pages", "pdf_bookmarks", "pdf_thumbnails", "pdf_page_image", "pdf_page_ocr"),
}

_READER_EXTENSIONS = frozenset(ext for group in _KIND_TOOLS for ext in group)


def _reader_extensions(names) -> set[str]:
    """道具の選択だけに使う拡張子を集める。"""
    found = set()
    for name in names:
        _, dot, suffix = str(name).rpartition(".")
        ext = dot + suffix.lower()
        if ext in _READER_EXTENSIONS:
            found.add(ext)
            if found == _READER_EXTENSIONS:
                break
    return found
