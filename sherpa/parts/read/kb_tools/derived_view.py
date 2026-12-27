"""`derived_view`（変換した本文のどちらを探す・読むか）の引数の検証と、MCP の道具の型への追加。
人向け MD と検索用 rag.md は行番号が違うため、検索と前後の読み取りで同じ値を使えるようにする。
"""
from __future__ import annotations

RAG = "rag"
HUMAN = "human"
VIEWS = (RAG, HUMAN)
INVALID_ERROR = "derived_view は rag か human を指定してください（省略は rag）。"

_READ_DESCRIPTION = (
    "読む本文。省略・rag は既定の本文（検索用の本文を優先）。human は変換した人向け Markdown。"
    "ripgrep_search の source が human の当たりは、行番号が既定の本文と違うので human を指定して読む。")
_DESCRIPTIONS = {
    "ripgrep_search": (
        "探す本文。省略・rag は既定（検索用の本文を優先し、テキスト・ソースも探す）。"
        "human は Office・PDF・画像を変換した人向け Markdown だけを探す（テキスト・ソースは探さない。画像の OCR の当たりは別に付く）。"
        "human の当たりの前後は、同じ derived_view と line を read_around・read_doc に渡して読む。"),
    "read_around": _READ_DESCRIPTION,
    "read_doc": _READ_DESCRIPTION,
}


def parse(args: dict) -> tuple[bool, str | None]:
    """`(人向けか, エラー文)`。省略・null は既定の rag。綴り違いを既定へ読み替えず、エラーにする。"""
    view = args.get("derived_view")
    if view is None:
        return False, None
    if view not in VIEWS:
        return False, INVALID_ERROR
    return view == HUMAN, None


def prop(name: str) -> dict:
    """道具 `name` の `derived_view` の型。共有の型（`agentic_search._PARAMS_READ_DOC`）と MCP の一覧の両方がここから作る。"""
    return {"type": "string", "enum": list(VIEWS), "description": _DESCRIPTIONS[name]}


def with_schema(defs: list) -> list:
    """対応する道具の型に `derived_view` を足した一覧。元の型は API 経路と共有なので書き換えない。"""
    out = []
    for d in defs:
        if d["name"] in _DESCRIPTIONS:
            schema = d["inputSchema"]
            d = {**d, "inputSchema": {**schema, "properties": {**schema.get("properties", {}), "derived_view": prop(d["name"])}}}
        out.append(d)
    return out


def without_schema(defs: list) -> list:
    """`derived_view` を除いた一覧（共有の型が持つ分も外す）。元の型は書き換えない。"""
    out = []
    for d in defs:
        schema = d["inputSchema"]
        props = schema.get("properties", {})
        if "derived_view" in props:
            d = {**d, "inputSchema": {**schema, "properties": {k: v for k, v in props.items() if k != "derived_view"}}}
        out.append(d)
    return out
