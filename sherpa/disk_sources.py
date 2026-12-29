"""原本の種類別の係数と Office ファイルの中身を使った容量の見積もり。"""
from __future__ import annotations

import logging
import math
import re
import time
import zipfile
from array import array
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache

from . import embed_config
from .ingest.ooxml import word as ooxml_word

_log = logging.getLogger("sherpa")
MB = 1_000_000
# 派生物（md／rag／ir）の 1 ファイルあたり固定分（サイドカー約 9 本×4KB）と、検索キャッシュ等の全ファイル共通分。
_DERIVED_FILE_BYTES = 40 * 1024
# OOXML の中身を数える上限。XML 1 本・1 ファイルで読む量（展開後のバイト）を超えたら、読めた範囲の密度で全体へ外挿する。
# 数える時間の合計を使い切ったら、残りのファイルは族の係数の式に戻す。
_MEASURE_PART_BYTES = 8 * 1024 * 1024
_MEASURE_FILE_BYTES = 32 * 1024 * 1024
_MEASURE_READ_BYTES = 1024 * 1024

# 1 チャンクの本文の上限（字）。表の行（セルの並び）が _CHUNK_CHARS、段落・図形の文字列が _SPAN_CHARS を超えると複数のチャンクに分かれる。
_CHUNK_CHARS = 1800
_SPAN_CHARS = 1200
# 表の 1 セルが rag.md に出るときの飾り（項目名・括弧）の目安（字）。
_XLSX_CELL_DECOR_CHARS = 12

# 数えた要素から派生物（md／rag／ir・assets 込み）のバイト数を出す係数。実際に変換した結果への当てはめを約 1 割安全側に丸めた固定値。
# 字数あたりの値は日本語（UTF-8 で 1 字 3 バイト）の文書で当てはめたもので、英数字だけの文書では多めに見える。
_XLSX_DERIVED_PER_CELL = 110
_XLSX_DERIVED_PER_ROW = 340
_XLSX_DERIVED_PER_CHAR = 8
_DOCX_DERIVED_PER_PARA = 380
_DOCX_DERIVED_PER_CELL = 60
_DOCX_DERIVED_PER_ROW = 850
_DOCX_DERIVED_PER_CHAR = 8
_PPTX_DERIVED_PER_CHUNK = 620
_PPTX_DERIVED_PER_ROW = 1000
_PPTX_DERIVED_PER_CHAR = 8


@dataclass(frozen=True)
class Coef:
    derived_ratio: float       # 原本 1 バイトあたりの派生物（md／rag／ir・assets 込み）
    derived_file: int          # 原本 1 ファイルあたりの派生物の固定分
    chunks_per_mb: float       # 原本 1MB あたりのチャンク数
    chunks_file: float         # 原本 1 ファイルあたりのチャンク数
    es_chunk_bytes: int        # チャンク 1 件の ES の本文（ベクトルを除く。ベクトルの無いチャンクも入る）
    embedded: bool             # ベクトルを持つか
    cache_ratio: float = 0.0   # 変換前処理のキャッシュ（旧形式の変換結果）
    vec_ratio: float = 1.0     # チャンクのうちベクトルを持つ割合（表の行・同じ節の続きは束ねて 1 本）


# 派生物の比は document.json を書かない分（実測で派生物の約 25%）を引いて安全側に丸めた値。
# ベクトルの割合は束ねによる縮み（本文 2.2〜3 倍・表 4.6〜20 行/束）の小さい側。
COEFS: dict[str, Coef] = {
    "pdf": Coef(2.4, _DERIVED_FILE_BYTES, 1900, 4, 1000, True, vec_ratio=0.5),
    "docx": Coef(1.2, _DERIVED_FILE_BYTES, 650, 4, 1000, True, vec_ratio=0.5),
    "xlsx": Coef(2.8, _DERIVED_FILE_BYTES, 620, 4, 1000, True, vec_ratio=0.25),
    "pptx": Coef(1.0, _DERIVED_FILE_BYTES, 720, 4, 1000, True, vec_ratio=0.5),
    "legacy": Coef(0.8, _DERIVED_FILE_BYTES, 1900, 4, 1000, True, cache_ratio=0.5, vec_ratio=0.5),
    "image": Coef(0.9, _DERIVED_FILE_BYTES, 0, 1, 1200, True),
    # document は通常の本文（埋め込み対象）、text は軽量テキスト枠（全文検索だけ）。本文の容量は同じ式で見る。
    "document": Coef(0.0, 0, 200, 1, 6000, True),
    "text": Coef(0.0, 0, 200, 1, 6000, False),
    "source": Coef(0.0, 0, 0, 0, 0, False),
    "other": Coef(0.0, 0, 0, 0, 0, False),
}
FAMILIES = tuple(COEFS) + ("archive",)


def xlsx_vector_ratio(max_rows: int) -> float:
    """表と判定できない xlsx のチャンクがベクトルを持つ割合。行数の設定が小さいときだけ上げ、大きくても実測の係数より下げない。"""
    return max(COEFS["xlsx"].vec_ratio, 1 / max_rows)


class MeasuredTables(tuple):
    """`(派生物のバイト数, チャンク数)`。`vectors[n - 1]` は、表をまとめる行数の上限が n のときのベクトルの本数。"""

    def __new__(cls, values, vectors=()):
        self = super().__new__(cls, values)
        self.vectors = array("d", vectors)
        return self


def add_xlsx_vectors(counts: dict, measured) -> None:
    """行数の設定ごとのベクトルの本数を、その対象のチャンク数と一緒に合算する。本数の無い結果は係数の式に任せる。"""
    vectors = getattr(measured, "vectors", None)
    if vectors:
        known = counts.setdefault("xlsx_vectors", {"chunks": 0.0, "by_rows": [0.0] * len(vectors)})
        known["chunks"] += measured[1]
        known["by_rows"] = [a + b for a, b in zip(known["by_rows"], vectors)]


def xlsx_vectors(counts: dict, chunks: float, max_rows: int | None) -> float:
    """全 xlsx のベクトルの本数。中身を数えた分は表の行数と境界から、残りのチャンクは係数で見る。"""
    if max_rows is None:
        max_rows = embed_config.EMBED_TABLE_MAX_ROWS_DEFAULT
    known = counts.get("xlsx_vectors")
    if not known:
        return chunks * xlsx_vector_ratio(max_rows)
    return known["by_rows"][max_rows - 1] + (chunks - known["chunks"]) * xlsx_vector_ratio(max_rows)


# ---- 数えた結果の集計 ----

_MEASURED_FAMILIES = ("docx", "xlsx", "pptx")


class MeasuredSources(dict):
    """中身を数えた結果 `{相対パス: (派生物のバイト数, チャンク数)}`。`media` は埋め込み画像の数（数えられた資料だけ）。"""

    def __init__(self, measured=(), media: dict | None = None):
        super().__init__(measured)
        self.media = dict(media or {})


def _new_counts() -> dict:
    # measured: 中身を数えられたファイルの [件数, 原本の大きさ, 派生物のバイト数, チャンク数]（族ごと）。
    return {"families": {f: [0, 0] for f in FAMILIES}, "legacy_max": 0,
            "measured": {f: [0, 0, 0.0, 0.0] for f in _MEASURED_FAMILIES}}


def _add(counts: dict, family: str, size: int, measured: tuple[float, float] | None = None,
         *, registration_rel: str | None = None, media: int | None = None) -> None:
    if family in _MEASURED_FAMILIES and media is not None:
        counts["ocr_media"] = counts.get("ocr_media", 0) + media
    elif family in _MEASURED_FAMILIES or family in ("legacy", "archive"):
        counts["ocr_unknown"] = counts.get("ocr_unknown", 0) + 1
    if registration_rel and family in {"docx", "xlsx", "pptx", "pdf", "legacy", "image"}:
        # 原本ごとの枠と md・rag・ir の下で、親階層をそれぞれ作り直す。
        key = "image_dirs" if family == "image" else "conversion_dirs"
        counts[key] = counts.get(key, 0) + 4 + 3 * registration_rel.count("/")
    c = counts["families"][family]
    c[0] += 1
    c[1] += size
    if family == "legacy" and size > counts["legacy_max"]:
        counts["legacy_max"] = size
    if measured is not None:
        m = counts["measured"][family]
        m[0] += 1
        m[1] += size
        m[2] += measured[0]
        m[3] += measured[1]
        add_xlsx_vectors(counts, measured)


# ---- OOXML の中身を数える ----
# 設計: docs/design/operations.md「取り込み前のディスク容量の見積もり」

# 表と判定する最小の行数（見出しを含む）。
_TABLE_MIN_ROWS = 3
# 束の中の 1 行の見積もり: 行の位置、値の区切り、数値・日付（表示形式で長くなる分を含む）のバイト数。
_TABLE_POSITION_BYTES = 16
_TABLE_SEP_BYTES = 3
_TABLE_NUMBER_BYTES = 32


@dataclass(frozen=True)
class _GroupLimits:
    keys: tuple        # 行数の設定ごとの集計の項目名（1 行から上限まで）
    cell_chars: int    # 1 つの値の字数
    row_bytes: int     # 1 行のバイト数（改行を除く）
    body_bytes: int    # 出所・列名の行が最大のときに、表の行へ残るバイト数


@lru_cache(maxsize=1)
def _group_limits() -> _GroupLimits:
    # sherpa.es には disk_estimate を読むモジュールがあるため、循環しないようここで読む。
    from .es import row_groups

    return _GroupLimits(
        tuple(f"g{n}" for n in range(1, embed_config.EMBED_TABLE_MAX_ROWS_MAX + 1)),
        row_groups._ROW_GROUP_CELL_MAX_CHARS, row_groups._ROW_GROUP_ROW_MAX_BYTES,
        row_groups._ROW_GROUP_MAX_BYTES - 2 * row_groups._ROW_GROUP_HEAD_MAX_BYTES - 1)


def _table_groups(rows: int, size: int, max_rows: int) -> int:
    """連続する表 1 つのまとまりの数の上限。`size` は全行のバイト数（改行込み）。"""
    limits = _group_limits()
    widest = limits.row_bytes + 1
    always_fit = limits.body_bytes // widest   # どの行が最長でもバイト数では切れない行数
    groups = math.ceil(rows / min(max_rows, always_fit))
    if max_rows <= always_fit:
        return groups
    # バイト数で切れたまとまりは、少なくとも「残り－最長の 1 行」を使い切っている。
    return min(groups, rows // max_rows + size // (limits.body_bytes - widest + 1) + 1)


class _MeasureTimeout(Exception):
    """数える時間の上限を超えた。"""


_XLSX_T_RE = re.compile(rb"<t(?: [^<>]*)?>([^<]*)</t>")
_XLSX_PHONETIC_RE = re.compile(rb"<rPh[ >]")
_XLSX_REF_RE = re.compile(rb' r="([A-Z]{1,3})([0-9]{1,7})"')
_DOCX_T_RE = re.compile(rb"<w:t(?: [^>]*)?>([^<]*)</w:t>")
_DOCX_ROW_RE = re.compile(rb"<w:tr[ >]")
_PPTX_T_RE = re.compile(rb"<a:t(?: [^>]*)?>([^<]*)</a:t>")
_PPTX_ROW_RE = re.compile(rb"<a:tr[ >]")
_PPTX_FRAME_RE = re.compile(rb"<p:graphicFrame[ >].*?</p:graphicFrame>", re.DOTALL)
_XML_ENTITY_RE = re.compile(rb"&#?\w+;")


def _text_chars(texts: list[bytes]) -> int:
    """XML の文字列の字数（文字参照は 1 字。前後の空白は数えない）。"""
    return len(_XML_ENTITY_RE.sub(b"x", b"".join(texts)).decode("utf-8", "ignore").strip())


def _stream_parts(zf: zipfile.ZipFile, info: zipfile.ZipInfo, sep: bytes, step, *, cap: int,
                  deadline: float) -> float:
    """XML 1 本を先頭から `cap` バイトまで読み、`sep`（要素の終わり）で区切るたびに `step(区切り)` を呼ぶ。

    戻り値は外挿の倍率（全体の大きさ ÷ 数えた範囲の大きさ。全体を読めたら 1.0）。本文はメモリに溜めず、区切り 1 つぶんだけ持つ。
    """
    read = consumed = 0
    carry = b""
    complete = False
    # ExcelではシートごとにXMLの接頭辞が異なる。外挿の分母には正規化前のバイト数を使う。
    xlsx = sep in (b"</row>", b"</si>")
    delimiter = re.compile(rb"</(?:[^\s<>/:]+:)?" + sep[2:]) if xlsx else None
    with zf.open(info) as fh:
        while read < cap:
            if time.monotonic() > deadline:
                raise _MeasureTimeout()
            chunk = fh.read(min(_MEASURE_READ_BYTES, cap - read))
            if not chunk:
                complete = True
                break
            read += len(chunk)
            buf = carry + chunk
            parts = delimiter.split(buf) if delimiter and b":" in buf else buf.split(sep)
            carry = parts.pop()
            for seg in parts:
                if xlsx and b":" in seg:
                    seg = re.sub(rb"(</?)[^\s<>/:]+:", rb"\1", seg)
                step(seg)
            consumed = read - len(carry)
    if complete or read >= info.file_size:
        if carry:
            step(carry)
        return 1.0
    if consumed <= 0:
        raise ValueError("区切りが見つからない")
    return info.file_size / consumed


def _scan_parts(zf: zipfile.ZipFile, infos: list, sep: bytes, new_acc, step, deadline: float, finish=None) -> dict:
    """`infos` の XML を順に数える。XML ごとの倍率と、1 ファイルで読む合計の上限で読めなかった XML の分を掛けて合算する。
    `finish`（省略可）は XML を 1 本読み終えるたびに、倍率を掛ける前の集計を渡して呼ぶ。

    `_` で始まる項目は XML をまたがない作業用の値（倍率を掛けず合算もしない）。`_spent` は読んだバイト数（1 ファイルの上限を他の XML と分け合う）。
    """
    budget = _MEASURE_FILE_BYTES
    total_size = scanned_size = 0
    out = new_acc()
    for info in infos:
        total_size += info.file_size
        if budget <= 0:
            continue
        cap = min(_MEASURE_PART_BYTES, budget)
        acc = new_acc()
        scale = _stream_parts(zf, info, sep, lambda seg, acc=acc: step(acc, seg), cap=cap, deadline=deadline)
        if finish is not None:
            finish(acc)
        budget -= min(info.file_size, cap)
        scanned_size += info.file_size
        for k, v in acc.items():
            if not k.startswith("_"):
                out[k] += v * scale
    out["_spent"] = _MEASURE_FILE_BYTES - budget
    if scanned_size and total_size > scanned_size:
        rest = total_size / scanned_size
        for k in out:
            if not k.startswith("_"):
                out[k] *= rest
    return out


def _scan_elements(zf: zipfile.ZipFile, groups: list, step, budget: int, deadline: float) -> tuple[dict, int, int]:
    """本体以外の XML（`groups` は `(XML の一覧, 1 要素の終わり)` の並び）を、要素ごとに `step(acc, 区切り)` で数える。

    戻り値は `(合算, 数えられなかった XML の ZIP 上の大きさ, 読んだバイト数)`。1 ファイルで読む合計の上限（`budget`）を使い切った後の XML と、
    区切りが見つからず読めなかった XML は数えず、その大きさを返す（呼び出し側が族の係数の式で見積もる）。
    """
    out = {"chunks": 0.0, "paras": 0.0, "chars": 0.0}
    uncounted = spent = 0
    for infos, sep in groups:
        for info in infos:
            if budget <= 0:
                uncounted += info.compress_size
                continue
            cap = min(_MEASURE_PART_BYTES, budget)
            acc = dict.fromkeys(out, 0.0)
            used = min(info.file_size, cap)
            budget -= used
            spent += used
            try:
                scale = _stream_parts(zf, info, sep, lambda seg, acc=acc: step(acc, seg), cap=cap, deadline=deadline)
            except ValueError:
                uncounted += info.compress_size
                continue
            for k, v in acc.items():
                out[k] += v * scale
    return out, uncounted, spent


def _unique_media(zf: zipfile.ZipFile) -> tuple[int, int]:
    """埋め込み画像の（個数, バイト数）。同じ中身（CRC と大きさが同じ）は 1 つと数える（派生物の assets は中身で重複を除く）。"""
    seen: dict = {}
    for info in zf.infolist():
        if "/media/" in info.filename and not info.is_dir():
            seen.setdefault((info.CRC, info.file_size), info.file_size)
    return len(seen), sum(seen.values())


def _zip_of(source):
    """`source`（パス・ストリーム）の ZIP を開く。開いてある `ZipFile` はそのまま使い、閉じない。"""
    return nullcontext(source) if isinstance(source, zipfile.ZipFile) else zipfile.ZipFile(source)


def count_ooxml_media(source) -> int | None:
    """docx／xlsx／pptx に埋め込まれた画像の数（ZIP の目次だけを読む）。開けない・壊れているときは None（0 枚とは区別する）。"""
    try:
        with _zip_of(source) as zf:
            return _unique_media(zf)[0]
    except Exception:
        _log.debug("disk_estimate: 埋め込み画像を数えられませんでした", exc_info=True)
        return None


def _plain_text(texts: list[bytes]) -> str:
    """`_text_chars` と同じ字数の文字列。文字参照は 3 バイトの 1 字に置き換え、バイト数を小さく見ない。"""
    return _XML_ENTITY_RE.sub("…".encode(), b"".join(texts)).decode("utf-8", "ignore").strip()


def _cut_size(text: str) -> int:
    """束の中で切られた後の値のバイト数。"""
    return len(text[:_group_limits().cell_chars].encode("utf-8"))


@lru_cache(maxsize=1024)
def _column_number(name: bytes) -> int:
    n = 0
    for ch in name:
        n = n * 26 + ch - 64
    return n


def _xlsx_value(tag: bytes, body: bytes, sizes) -> tuple[bool, int]:
    """1 つのセルの `(文字列か, 束の中でのバイト数)`。`sizes` は共有文字列ごとのバイト数（読めた範囲だけ）。"""
    if b' t="inlineStr"' in tag:
        return True, _cut_size(_plain_text(_XLSX_T_RE.findall(body)))
    shared = b' t="s"' in tag
    if not shared and b' t="str"' not in tag:
        return False, _TABLE_NUMBER_BYTES
    value = body.partition(b"<v>")[2].partition(b"</v>")[0]
    if not shared:
        return True, _cut_size(_plain_text([value]))
    try:
        return True, sizes[int(value)]
    except (ValueError, IndexError):
        return True, _group_limits().cell_chars * 4


def _xlsx_row_shape(seg: bytes, sizes) -> tuple | None:
    """1 行の `(行番号, 最初の列, 最後の列, 値の数, 全部が文字列か, 値のバイト数)`。セルの位置が分からなければ None。"""
    first = last = number = None
    size = count = 0
    text_only = True
    for piece in seg.split(b"</c>")[:-1]:
        start = piece.rfind(b"<c ")
        end = piece.find(b">", start) if start >= 0 else -1
        ref = _XLSX_REF_RE.search(piece[start:end]) if end >= 0 else None
        if ref is None:
            return None
        last = _column_number(ref.group(1))
        if first is None:
            first, number = last, int(ref.group(2))
        is_text, value_size = _xlsx_value(piece[start:end], piece[end + 1:], sizes)
        text_only = text_only and is_text
        size += value_size
        count += 1
    return number, first, last, count, text_only, size


def _close_table(acc: dict) -> None:
    run, acc["_run"] = acc["_run"], None
    if run is None:
        return
    if run["rows"] < _TABLE_MIN_ROWS:
        acc["other"] += run["rows"]
        return
    for n, key in enumerate(_group_limits().keys, 1):
        acc[key] += _table_groups(run["rows"], run["size"], n)


def _table_step(acc: dict, seg: bytes, sizes) -> None:
    """空の列が無い文字列だけの行を見出しとし、その列の範囲に 2 つ以上の値を持つ行が続く間を 1 つの表とみなす。

    空行・列の範囲の外の値・値が 1 つの行で表を区切る。表に入らない行は `other` に数える。
    """
    shape = _xlsx_row_shape(seg, sizes)
    if shape is None:
        _close_table(acc)
        acc["other"] += 1
        return
    number, first, last, count, text_only, size = shape
    run = acc["_run"]
    if run is None or number != run["next"] or count < 2 or first < run["first"] or last > run["last"]:
        _close_table(acc)
        if count < 2 or not text_only or last - first + 1 != count:
            acc["other"] += 1
            return
        run = acc["_run"] = {"first": first, "last": last, "rows": 0, "size": 0}
    width = run["last"] - run["first"] + 1
    run["next"] = number + 1
    run["rows"] += 1
    run["size"] += min(_group_limits().row_bytes, _TABLE_POSITION_BYTES + size + _TABLE_SEP_BYTES * width) + 1


def _xlsx_step(acc: dict, seg: bytes, sizes) -> None:
    n = seg.count(b"</c>")
    if not n:
        return
    acc["rows"] += 1
    acc["cells"] += n
    acc["strs"] += seg.count(b' t="s"')
    if b"<is>" in seg:
        acc["inline"] += _text_chars(_XLSX_T_RE.findall(seg))
    _table_step(acc, seg, sizes)


def _without_phonetic(seg: bytes) -> bytes:
    # 閉じタグがないときに開始位置ごとに末尾まで探索し直さない。
    start = 0
    parts = []
    while match := _XLSX_PHONETIC_RE.search(seg, start):
        end = seg.find(b"</rPh>", match.end())
        if end < 0:
            raise ValueError("ふりがなの終端がありません")
        parts.append(seg[start:match.start()])
        start = end + len(b"</rPh>")
    if seg.count(b"</rPh>") != len(parts):
        raise ValueError("ふりがなの開始位置がありません")
    if not parts:
        return seg
    parts.append(seg[start:])
    return b"".join(parts)


def _scan_xlsx(zf: zipfile.ZipFile, deadline: float) -> dict:
    sheets = [i for i in zf.infolist() if i.filename.startswith("xl/worksheets/") and i.filename.lower().endswith(".xml")]
    if not sheets:
        raise ValueError("シートが無い")
    # 文字列セルの字数は、共有文字列表の 1 件あたりの平均字数 × 参照するセル数で見る（ふりがなは描画されないので除く）。
    avg = 0.0
    sizes = bytearray()
    try:
        shared = zf.getinfo("xl/sharedStrings.xml")
    except KeyError:
        shared = None
    if shared is not None and shared.file_size:
        tally = [0, 0]

        def _si(seg: bytes) -> None:
            if b"<si" not in seg:
                return
            text = _plain_text(_XLSX_T_RE.findall(_without_phonetic(seg)))
            tally[0] += 1
            tally[1] += len(text)
            sizes.extend(bytes(seg.count(b"<si/>")))   # 空の要素も番号を 1 つ使う
            sizes.append(_cut_size(text))
        _stream_parts(zf, shared, b"</si>", _si, cap=_MEASURE_PART_BYTES, deadline=deadline)
        avg = tally[1] / tally[0] if tally[0] else 0.0
    keys = _group_limits().keys
    acc = _scan_parts(zf, sheets, b"</row>", lambda: {
        "rows": 0.0, "cells": 0.0, "strs": 0.0, "inline": 0.0, "other": 0.0, "_run": None, **dict.fromkeys(keys, 0.0)},
        lambda acc, seg: _xlsx_step(acc, seg, sizes), deadline, finish=_close_table)
    media_n, media_bytes = _unique_media(zf)
    return {"rows": acc["rows"], "cells": acc["cells"], "text": acc["strs"] * avg + acc["inline"],
            "other_rows": acc["other"], "table_groups": [acc[k] for k in keys],
            "media_n": media_n, "media_bytes": media_bytes}


def _docx_step(acc: dict, seg: bytes) -> None:
    acc["_depth"] = max(0, acc["_depth"] + seg.count(b"<w:tbl>") - seg.count(b"</w:tbl>"))
    acc["trows"] += len(_DOCX_ROW_RE.findall(seg))
    chars = _text_chars(_DOCX_T_RE.findall(seg))
    if chars:
        acc["chars"] += chars
        if acc["_depth"]:
            acc["tcells"] += 1
        else:
            acc["paras"] += 1
            acc["chunks"] += math.ceil(chars / _SPAN_CHARS)


def _docx_element_step(acc: dict, seg: bytes) -> None:
    """ヘッダー・フッター（パートごと）、脚注・文末脚注・コメント（1 件ごと）は、段落をつないだ 1 要素として数える。"""
    chars = _text_chars(_DOCX_T_RE.findall(seg))
    if chars:
        acc["paras"] += 1
        acc["chars"] += chars
        acc["chunks"] += math.ceil(chars / _SPAN_CHARS)


def _docx_extra_parts(zf: zipfile.ZipFile) -> list:
    """取り込みが本文のほかに読む部品（`ingest/ooxml/word.py` の `header_footer_names`・`footnotes`・`endnotes`・`comments`）。"""
    headers, footers = ooxml_word.header_footer_names(zf)
    names = set(zf.namelist())

    def infos(parts: list) -> list:
        return [zf.getinfo(n) for n in parts if n in names]
    return [(infos(headers), b"</w:hdr>"), (infos(footers), b"</w:ftr>"),
            (infos(["word/footnotes.xml"]), b"</w:footnote>"), (infos(["word/endnotes.xml"]), b"</w:endnote>"),
            (infos(["word/comments.xml"]), b"</w:comment>")]


def _scan_docx(zf: zipfile.ZipFile, deadline: float) -> dict:
    acc = _scan_parts(zf, [zf.getinfo("word/document.xml")], b"</w:p>", lambda: {
        "paras": 0.0, "chunks": 0.0, "tcells": 0.0, "trows": 0.0, "chars": 0.0, "_depth": 0}, _docx_step, deadline)
    extra, uncounted, _ = _scan_elements(zf, _docx_extra_parts(zf), _docx_element_step,
                                         _MEASURE_FILE_BYTES - acc["_spent"], deadline)
    media_n, media_bytes = _unique_media(zf)
    return {"paras": acc["paras"] + extra["paras"], "chunks": acc["chunks"] + extra["chunks"],
            "tcells": acc["tcells"], "trows": acc["trows"], "text": acc["chars"] + extra["chars"],
            "uncounted_bytes": uncounted, "media_n": media_n, "media_bytes": media_bytes}


def _pptx_step(acc: dict, seg: bytes) -> None:
    texts = _PPTX_T_RE.findall(seg)
    if not texts:
        return
    acc["chars"] += _text_chars(texts)
    if b"<a:tr" in seg:
        acc["trows"] += len(_PPTX_ROW_RE.findall(seg))
        texts = _PPTX_T_RE.findall(_PPTX_FRAME_RE.sub(b"", seg))
    chars = _text_chars(texts) if texts else 0
    if chars:
        acc["chunks"] += math.ceil(chars / _SPAN_CHARS)


def _scan_pptx_frames(zf: zipfile.ZipFile, infos: list, deadline: float, budget: int) -> tuple[float, int, int]:
    """スライドの雛形（レイアウト・マスター・ノートマスター）に出る文字列のチャンク数。XML ごとに、同じ段落の文字列は 1 つと数える。

    1 ファイルで読む合計の上限（`budget`）で読めなかった XML は、読めた XML の平均で見る。1 本も読めなかったときは数えられなかった XML の ZIP 上の大きさを返す。
    戻り値は `(チャンク数, 数えられなかった大きさ, 読んだバイト数)`。
    """
    spent = 0
    total = 0.0
    done = 0
    for info in infos:
        if budget <= 0:
            break
        seen: set = set()

        def paragraph(seg: bytes, seen=seen) -> None:
            text = b"".join(_PPTX_T_RE.findall(seg)).strip()
            if text:
                seen.add(text)
        scale = _stream_parts(zf, info, b"</a:p>", paragraph, cap=min(_MEASURE_PART_BYTES, budget), deadline=deadline)
        used = min(info.file_size, _MEASURE_PART_BYTES)
        budget -= used
        spent += used
        total += len(seen) * scale
        done += 1
    if not done:
        return 0.0, sum(i.compress_size for i in infos), spent
    return total * len(infos) / done, 0, spent


def _pptx_note_step(acc: dict, seg: bytes) -> None:
    """発表者ノートは、スライド 1 枚のノート全体を 1 要素として数える。"""
    chars = _text_chars(_PPTX_T_RE.findall(seg))
    if chars:
        acc["chars"] += chars
        acc["chunks"] += math.ceil(chars / _SPAN_CHARS)


def _scan_pptx(zf: zipfile.ZipFile, deadline: float) -> dict:
    names = zf.namelist()
    slides = [zf.getinfo(n) for n in names if n.startswith("ppt/slides/") and n.endswith(".xml") and n.count("/") == 2]
    frames = [zf.getinfo(n) for n in names if n.endswith(".xml") and n.count("/") == 2 and
              n.startswith(("ppt/slideLayouts/", "ppt/slideMasters/", "ppt/notesMasters/"))]
    notes = [zf.getinfo(n) for n in names if n.startswith("ppt/notesSlides/") and n.endswith(".xml") and n.count("/") == 2]
    if not slides:
        raise ValueError("スライドが無い")
    on_slides = _scan_parts(zf, slides, b"</p:sp>", lambda: {"chunks": 0.0, "trows": 0.0, "chars": 0.0},
                            _pptx_step, deadline)
    budget = _MEASURE_FILE_BYTES - on_slides["_spent"]
    frame_chunks, frames_uncounted, spent = _scan_pptx_frames(zf, frames, deadline, budget)
    on_notes, notes_uncounted, _ = _scan_elements(zf, [(notes, b"</p:notes>")], _pptx_note_step, budget - spent, deadline)
    media_n, media_bytes = _unique_media(zf)
    return {"chunks": on_slides["chunks"] + on_notes["chunks"], "frame_chunks": frame_chunks,
            "trows": on_slides["trows"], "text": on_slides["chars"] + on_notes["chars"],
            "uncounted_bytes": frames_uncounted + notes_uncounted, "media_n": media_n, "media_bytes": media_bytes}


def _estimate_xlsx(f: dict) -> tuple[float, float]:
    rows, cells, text = f["rows"], f["cells"], f["text"]
    splits = max(1, math.ceil((cells * _XLSX_CELL_DECOR_CHARS + text) / rows / _CHUNK_CHARS)) if rows else 1
    derived = (cells * _XLSX_DERIVED_PER_CELL + rows * _XLSX_DERIVED_PER_ROW + text * _XLSX_DERIVED_PER_CHAR
               + f["media_bytes"])
    # 画像のチャンクは束ねないため、1 枚に 1 本のベクトルを見込む。
    vectors = (splits * (groups + f["other_rows"] * xlsx_vector_ratio(n)) + f["media_n"]
               for n, groups in enumerate(f["table_groups"], 1))
    return MeasuredTables((derived, rows * splits + f["media_n"]), vectors)


def _uncounted(family: str, f: dict) -> tuple[float, float]:
    """数えられなかった XML の分を、族の係数の式（ZIP 上の大きさあたり）で見積もった `(派生物のバイト数, チャンク数)`。"""
    c = COEFS[family]
    size = f.get("uncounted_bytes", 0)
    return size * c.derived_ratio, size / MB * c.chunks_per_mb


def _estimate_docx(f: dict) -> tuple[float, float]:
    derived = (f["paras"] * _DOCX_DERIVED_PER_PARA + f["tcells"] * _DOCX_DERIVED_PER_CELL
               + f["trows"] * _DOCX_DERIVED_PER_ROW + f["text"] * _DOCX_DERIVED_PER_CHAR + f["media_bytes"])
    rest_derived, rest_chunks = _uncounted("docx", f)
    return derived + rest_derived, f["chunks"] + f["trows"] + f["media_n"] + rest_chunks


def _estimate_pptx(f: dict) -> tuple[float, float]:
    chunks = f["chunks"] + f["frame_chunks"]
    derived = (chunks * _PPTX_DERIVED_PER_CHUNK + f["trows"] * _PPTX_DERIVED_PER_ROW
               + f["text"] * _PPTX_DERIVED_PER_CHAR + f["media_bytes"])
    rest_derived, rest_chunks = _uncounted("pptx", f)
    return derived + rest_derived, chunks + f["trows"] + f["media_n"] + rest_chunks


_SCANNERS = {"xlsx": (_scan_xlsx, _estimate_xlsx), "docx": (_scan_docx, _estimate_docx),
             "pptx": (_scan_pptx, _estimate_pptx)}


def measure_ooxml(source, family: str, *, deadline: float) -> tuple[float, float] | None:
    """docx／xlsx／pptx の ZIP の中の XML を軽く数えて、`(派生物のバイト数, チャンク数)` を見積もる。

    数えるのは要素の数と文字数だけで、本文は外へ出さない。読む量・時間には上限があり（標本から外挿）、
    開けない・壊れている・上限を超えたファイルは None（呼び出し側が族の係数の式に戻す）。例外は送出しない。
    xlsx の結果は `MeasuredTables`（同じ 2 要素の組に、行数の設定ごとのベクトルの本数を添えたもの）。
    """
    scan, estimate = _SCANNERS[family]
    try:
        with _zip_of(source) as zf:
            return estimate(scan(zf, deadline))
    except _MeasureTimeout:
        return None
    except Exception:
        _log.debug("disk_estimate: 中身を数えられませんでした（係数の式で見積もります）", exc_info=True)
        return None
