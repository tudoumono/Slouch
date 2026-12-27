"""取り込み前のディスク容量の見積もり（警告だけ・取り込みは止めない）。

登録・更新のボタンを押したあと、始める前に「取り込みに必要な空き」と「今の空き」を見せる。
原本は読み取り専用で歩く（stat と、docx／xlsx／pptx の ZIP の中の XML の要素数・字数を数えるだけ。本文は外へ出さない）。
書き込み先ごとに必要量を出し、同じファイルシステムの分は合算して空きと比べる。
設計: docs/design/operations.md「取り込み前のディスク容量の見積もり」
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import disk_estimate_dim, embed_config, es_publish, log_files, log_setup, scope_infer, store, table_rows, worlds; from .es import embed_cache, indices
from .ingest import text_kind; from .ingest.derived import base, ocr_routes
from .ingest.analyzers import registry as analyzer_registry
from .ingest.archive_extract import archive_kind
from .disk_sources import COEFS, FAMILIES, MB, _DERIVED_FILE_BYTES, add_xlsx_vectors, count_ooxml_media, measure_ooxml, xlsx_vectors
from . import disk_estimate_cache
from .disk_estimate_cache import _cache_row_bytes, _f32_row_bytes, _uses_large_cache_pages

_log = logging.getLogger("sherpa")

GIB = 1024 ** 3

# ---- 係数（この Mac での実測から安全側に丸めた固定値。根拠は設計書の表） ----

# 判定: 空き < 必要量 は「足りない」、空き < 必要量×1.2 は「余裕が少ない」。
TIGHT_FACTOR = 1.2
# ES は使用率が 90% を超えると新しい索引を作れなくなる（ES 側の既定）ため、取り込み後の使用率がこれ以上なら「余裕が少ない」に上げる。
ES_WATERMARK = 0.90

_DERIVED_ALL_FILE_BYTES = 512
# 変換結果のキャッシュは派生物とハードリンクで同じ実体を共有する。リンク分のメタ情報として派生物の 2% を足す。
_CONV_CACHE_OVERHEAD = 0.02

# 埋め込み（1 次元 1 バイトで持つ）: ES は取り込みが終わって詰めた後で 1 次元あたり 3.5B（ベクトル本体と HNSW。_source には入らない）、
# 取り込み中は一時的な写し（recovery source）で膨らむので終わった後の 2.5 倍で見る。
# 埋め込みキャッシュ（SQLite）は 1 次元 1B ＋ 1 行ぶんの固定分。
_ES_VECTOR_BYTES_PER_DIM = 3.5
_ES_PEAK_FACTOR = es_publish.ES_PEAK_FACTOR
_EMBED_CACHE_BYTES_PER_DIM = disk_estimate_cache._EMBED_CACHE_BYTES_PER_DIM
_EMBED_CACHE_ROW_BYTES = disk_estimate_cache._EMBED_CACHE_ROW_BYTES
_F32_PAGE_BYTES = disk_estimate_cache._F32_PAGE_BYTES

# Neo4j: ストアの下限（トランザクションログのセグメント等）とファイルあたりの目安。
_NEO4J_FIXED_INITIAL = GIB
_NEO4J_FIXED_UPDATE = 256 * 1024 * 1024
_NEO4J_SOURCE_FILE_BYTES = 20 * 1024
_NEO4J_OTHER_FILE_BYTES = 4 * 1024

# OCR の結果（2 世代ぶん）。画像 1 枚あたり、PDF 1MB あたり。
_OCR_IMAGE_BYTES = 24 * 1024
_OCR_PDF_BYTES_PER_MB = 120 * 1024
# OCR の文字を後から索引へ足す分。実測ではなく、上の結果の 1 世代ぶんが全部文字だった場合の推定。
# 断片は 1,000 字まで（`ocr_chunks.CHUNK_MAX_CHARS`）で、日本語 1 字 3 B と見る。断片ごとにベクトルを 1 本持つ。
_OCR_CHUNK_TEXT_BYTES = 3 * 1000
_OCR_IMAGE_CHUNKS = math.ceil(_OCR_IMAGE_BYTES / 2 / _OCR_CHUNK_TEXT_BYTES)
_OCR_PDF_CHUNKS_PER_MB = _OCR_PDF_BYTES_PER_MB / 2 / _OCR_CHUNK_TEXT_BYTES
_OCR_CHUNK_ES_BYTES = 6000

# ログは圧縮用の一時領域と、次の点検までに増える分を見込む。
_LOG_BASE_BYTES = 50 * 1024 * 1024
_LOG_PER_FILE_BYTES = 1024

# LibreOffice の一時ファイル（プロファイル・出力）。旧形式があるときだけ。
_TMP_BASE_BYTES = 64 * 1024 * 1024
_TMP_LEGACY_BYTES = 128 * 1024 * 1024
LEGACY_TMP_BASE_BYTES = _TMP_BASE_BYTES + _TMP_LEGACY_BYTES

# アーカイブは中身が分からないため、展開後の大きさを 3 倍、その派生物を展開後の 2 倍と置く。
_ARCHIVE_EXPAND = 3.0
_ARCHIVE_DERIVED_RATIO = 2.0
_ARCHIVE_CHUNKS_PER_MB = 650.0
_ARCHIVE_VEC_RATIO = 0.5

_MEASURE_BUDGET_SEC = 120
# 原本を歩く時間の上限（秒）。超えたら見積もりは失敗として扱い、取り込みは止めない。
_WALK_DEADLINE_SEC = 600
_STUCK_GRACE_SEC = 60
# 数え終えた結果を覚えておく時間（秒）。
_RESULT_TTL_SEC = 300
_FAILED_RETRY_SEC = 10
_MAX_RUNNING = 2  # 同時に数える場所の上限（超えた依頼は数え始めずに「数え中」を返し、画面の次の問い合わせで始める）


_OOXML = {".docx": "docx", ".xlsx": "xlsx", ".pptx": "pptx"}
_TEXT_EXT = frozenset({".txt", ".md", ".rst"}) | text_kind.DOCUMENT_EXT
# 取り込みが軽量テキスト枠に回さず埋め込む本文。`corpus_docs._NONCODE_DOCTYPE` の拡張子と揃える（ずれるとベクトルの分を見落とす）。
_DOCUMENT_EXT = frozenset({".txt", ".md", ".markdown"})

# 画面に出す置き場の名前（専門用語を避ける）。
PLACE_LABELS = {
    "derived": "変換した資料",
    "embed": "検索用の数値データ",
    "es": "全文検索の索引",
    "neo4j": "つながりのデータ",
    "ocr": "文字読み取りの結果",
    "logs": "記録（ログ）",
    "tmp": "作業用の一時領域",
}
PLACES = tuple(PLACE_LABELS)

STATUS_ORDER = {"ok": 0, "unknown": 1, "tight": 2, "short": 3}

_MEASURED_FAMILIES = ("docx", "xlsx", "pptx")
# ---- 原本を数える ----

class MeasuredSources(dict):
    """中身を数えた結果 `{相対パス: (派生物のバイト数, チャンク数)}`。`media` は埋め込み画像の数（数えられた資料だけ）。"""

    def __init__(self, measured=(), media: dict | None = None):
        super().__init__(measured)
        self.media = dict(media or {})


def _new_counts() -> dict:
    # measured: 中身を数えられたファイルの [件数, 原本の大きさ, 派生物のバイト数, チャンク数]（族ごと）。
    return {"families": {f: [0, 0] for f in FAMILIES}, "legacy_max": 0,
            "measured": {f: [0, 0, 0.0, 0.0] for f in _MEASURED_FAMILIES}}


def _family_sets() -> tuple[frozenset, frozenset]:
    source = frozenset(analyzer_registry.registered_extensions()) | text_kind.CODE_EXT
    return source, _TEXT_EXT


def family_of(rel: str, source_ext: frozenset, text_ext: frozenset) -> str:
    """原本の種類（係数の族）。拡張子だけで決める（中身は読まない）。"""
    if archive_kind(rel):
        return "archive"
    ext = os.path.splitext(rel.rpartition("/")[2])[1].lower()   # 守ること: 1 件ごとにパスの部品（PurePosixPath）を作らない
    if ext == ".pdf":
        return "pdf"
    if ext in _OOXML:
        return _OOXML[ext]
    if ext in base.LEGACY_OFFICE_EXT:
        return "legacy"
    if ext in base.RASTER_EVIDENCE_EXT:
        return "image"
    if ext in source_ext:
        return "source"
    if ext in _DOCUMENT_EXT:
        return "document"
    if ext in text_ext:
        return "text"
    return "other"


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


def count_sources(root, *, manifest: dict | None = None, deadline: float | None = None,
                  progress=None) -> tuple[dict, dict]:
    """原本を数える。戻り値は `(全体, 追加・変更分)`。

    ① 取り込みと同じ歩き方（`scope_infer.safe_files`）で列挙する ② 種類別に件数と大きさを足す
    ③ docx／xlsx／pptx は ZIP の中の XML を軽く数えて派生物とチャンクの見積もりを添える（`measure_ooxml`・時間の上限つき）
    ④ `manifest`（前回取り込みの明細）があれば、無いもの・値が違うものを「追加・変更分」にも足す。
    ⑤ 走査を終えたら、明細にあって見つからなかった件数（明細の件数－見つかった件数）を「消えた分」にする（列挙は同じ原本を 2 回出さない）。
    原本には書かない。パスは 1 件ずつ見て持ち続けない。
    """
    source_ext, text_ext = _family_sets()
    total, delta = _new_counts(), _new_counts()
    started = time.monotonic()
    measure_until = started + _MEASURE_BUDGET_SEC
    if deadline is not None:
        measure_until = min(measure_until, started + max(0.0, deadline - started) / 2)
    n = known = 0
    for rp, rel in scope_infer.safe_files(root, deadline=deadline):
        try:
            st = rp.stat()
        except OSError:
            continue
        fam = family_of(rel, source_ext, text_ext)
        changed = False
        if manifest is not None:
            prev = manifest.get(rel)
            known += prev is not None
            changed = prev is None or list(prev) != [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
        est = media = None
        # 更新で変わっていないファイルは数えない（足すのは追加・変更ぶんだけ。ES は今の実測と比べる）。
        if fam in _MEASURED_FAMILIES and (manifest is None or changed) and time.monotonic() < measure_until:
            est = measure_ooxml(rp, fam, deadline=measure_until)
            media = count_ooxml_media(rp)
        _add(total, fam, st.st_size, est, registration_rel=rel if not manifest else None, media=media)
        if changed:
            _add(delta, fam, st.st_size, est, registration_rel=rel if not manifest else None, media=media)
        n += 1
        if progress is not None and n % 500 == 0:
            progress(n)
    if progress is not None:
        progress(n)
    if manifest is not None and (deadline is None or time.monotonic() < deadline):
        delta["removed"] = len(manifest) - known  # 消えた原本だけでも索引は全部作り直す
    return total, delta


# ---- 必要量の計算 ----

class CacheFittedNeeds(dict):
    """`embed` を、残っている旧形式のキャッシュの 1 行の大きさに直し終えた必要量。`registration_cache_needs` で重ねて直さない。"""


def no_saved_vectors(wid: str) -> bool:
    """保存済みのベクトルが 1 件も無いと確かめられたか。次元の確認だけで作られた DB は「無い」、読めない DB は「あるかもしれない」と見る。"""
    try:
        return not embed_cache._has_vectors(wid)
    except OSError:
        _log.warning("disk_estimate: 保存済みの埋め込みの有無を確認できません: world=%s", wid, exc_info=True)
        return False


def registration_cache_needs(needs: dict, world: str | None, dim: int) -> dict:
    """新規作成または再開時に書き込むキャッシュの形式とページの大きさに合わせる。SQLite 接続でファイルを作らない。"""
    if not dim or not needs.get("embed") or isinstance(needs, CacheFittedNeeds):
        return needs

    old = _cache_row_bytes(dim)
    # 旧形式が残っていれば、中身を照合できなくてもその形式で追記する。
    new = _cache_row_bytes(dim, embed_cache.I8_PAGE_SIZE) if world is None else _append_row_bytes(world, dim)
    if new == old:
        return needs
    return {**needs, "embed": (needs["embed"] * new + old - 1) // old}


def append_needs(world: str, body_bytes: int, chunks: int, dim: int) -> dict:
    """公開中の索引へ断片を足すときの、書き込み中の最大の増分。`dim=0` はベクトルを持たない索引。"""
    es = (body_bytes + chunks * dim * _ES_VECTOR_BYTES_PER_DIM) * _ES_PEAK_FACTOR
    # SQLite は確定するまで、書いたページと同量の一時ファイルを DB の隣に持ちうる。
    embed = 2 * chunks * _append_row_bytes(world, dim) if dim else 0
    return {"es": math.ceil(es), "embed": embed}


def _append_row_bytes(world: str, dim: int) -> int:
    try:
        kind = embed_cache._embed_cache_kind(embed_cache._embed_cache_db_path(world))
    except Exception:
        _log.debug("disk_estimate: 埋め込みキャッシュの形式を確認できません", exc_info=True)
        kind = None
    if kind == "i8":
        return _cache_row_bytes(dim, embed_cache.I8_PAGE_SIZE if _uses_large_cache_pages(world) else 4096)
    if kind == "f32":
        return _f32_row_bytes(dim)
    # 旧形式の JSON と確認できない形式は、小数の表記の最大（24 字と区切り）で見る。
    return dim * 26 + _EMBED_CACHE_ROW_BYTES


def _ocr_additions(counts: dict, dim: int) -> dict:
    """文字読み取りの結果と、その文字を後から索引へ足す分の推定。画像の数が分からない資料は含まない（`ocr_unknown_files`）。"""
    images = counts["families"].get("image", (0, 0))[0] + counts.get("ocr_media", 0)
    pdf_mb = counts["families"].get("pdf", (0, 0))[1] / MB
    chunks = images * _OCR_IMAGE_CHUNKS + pdf_mb * _OCR_PDF_CHUNKS_PER_MB
    return {"ocr": images * _OCR_IMAGE_BYTES + pdf_mb * _OCR_PDF_BYTES_PER_MB,
            "es": chunks * (_OCR_CHUNK_ES_BYTES + _ES_VECTOR_BYTES_PER_DIM * dim),
            "embed": chunks * _cache_row_bytes(dim) if dim else 0.0}


def ocr_unknown_files(counts: dict) -> int:
    """画像の数が分からず、文字読み取りで増える分を見積もりに入れられなかった資料の数。"""
    unknown = counts.get("ocr_unknown", 0)
    return unknown if unknown and ocr_routes.ocr_enabled() else 0


def _family_needs(counts: dict, dim: int, max_rows: int | None = None) -> dict:
    """種類別の件数・大きさから、置き場ごとの必要量（バイト）を出す。`es` は取り込みが終わって詰めた後の大きさ。`max_rows` は表を 1 本のベクトルにまとめる行数。"""
    need = {"derived": 0.0, "embed": 0.0, "es": 0.0, "neo4j": 0.0, "ocr": 0.0}
    files = 0
    copies = 0.0
    for fam, (n, size) in counts["families"].items():
        if not n:
            continue
        files += n
        if fam == "archive":
            expanded = size * _ARCHIVE_EXPAND
            need["derived"] += expanded + expanded * _ARCHIVE_DERIVED_RATIO + n * _DERIVED_FILE_BYTES
            copies += expanded * _ARCHIVE_DERIVED_RATIO + n * _DERIVED_FILE_BYTES
            chunks = expanded / MB * _ARCHIVE_CHUNKS_PER_MB + 4 * n
            vecs = chunks * _ARCHIVE_VEC_RATIO
            need["es"] += chunks * 1000 + vecs * _ES_VECTOR_BYTES_PER_DIM * dim
            need["embed"] += vecs * _cache_row_bytes(dim) if dim else 0
            need["neo4j"] += n * _NEO4J_OTHER_FILE_BYTES
            continue
        c = COEFS[fam]
        # 中身を数えられたファイルは数えた値、残りは族の係数の式で見る。
        m_n, m_size, m_derived, m_chunks = counts.get("measured", {}).get(fam, (0, 0, 0.0, 0.0))
        rest_n, rest_size = n - m_n, size - m_size
        converted = c.derived_ratio * rest_size + c.derived_file * n + m_derived
        copies += converted
        need["derived"] += converted + c.cache_ratio * size
        chunks = c.chunks_per_mb * rest_size / MB + c.chunks_file * rest_n + m_chunks
        vecs = xlsx_vectors(counts, chunks, max_rows) if fam == "xlsx" else chunks * c.vec_ratio if c.embedded else 0
        need["es"] += chunks * c.es_chunk_bytes + vecs * _ES_VECTOR_BYTES_PER_DIM * dim
        if vecs and dim:
            need["embed"] += vecs * _cache_row_bytes(dim)
        need["neo4j"] += n * (_NEO4J_SOURCE_FILE_BYTES if fam == "source" else _NEO4J_OTHER_FILE_BYTES)
    need["derived"] += files * _DERIVED_ALL_FILE_BYTES
    dirs = counts.get("conversion_dirs", 0)
    if counts.get("image_dirs") and ocr_routes.ocr_enabled():
        dirs += counts["image_dirs"]
    # メタ情報の概算とディレクトリの見積もりが重なるため、大きい方を使う。
    need["derived"] = max(need["derived"] * (1 + _CONV_CACHE_OVERHEAD), need["derived"] + 4096 * dirs)
    # 書庫の展開先、旧形式の前処理、検索用の共通分は複製しない。
    need["cache_copy"] = copies
    if ocr_routes.ocr_enabled():
        for place, size in _ocr_additions(counts, dim).items():
            need[place] += size
    return need


def _logs_need(files: int, split_bytes: int) -> float:
    return float(split_bytes + _LOG_PER_FILE_BYTES * files)


def _tmp_need(counts: dict) -> float:
    files, total = counts["families"]["legacy"]
    if not files:
        return float(_TMP_BASE_BYTES)
    largest = counts["legacy_max"]
    live = largest
    if files > 1:
        from .ingest import mem_guard
        from .ingest.arms import legacy_prefetch

        # 先変換は先頭の 1 件だけ容量上限を超えても取り、通常変換の 1 件と並行する。
        workers = legacy_prefetch.worker_count()
        if workers:
            batch = min(legacy_prefetch.batch_size() * largest, max(mem_guard.soffice_batch_bytes(), largest))
            live = min(total, largest + workers * batch)
    # 同時に置く入力コピーと同量の出力を見込む。変換後の大きさに上限はない。
    return float(LEGACY_TMP_BASE_BYTES + 2 * live)


def manifest_needs(items: dict, dim: int, *, linked: bool = True, initial: bool = False,
                   measured: dict | None = None, max_rows: int | None = None) -> dict:
    """公開先の構築では、原本を再走査せず確認済み明細から全件分を見積もる。"""
    if max_rows is None and dim:   # 選択中の公開先を作ったときの行数
        max_rows = embed_config.effective_embed_table_max_rows((table_rows.binding.current() or {}).get("settings"))
    counts = _new_counts()
    source_ext, text_ext = _family_sets()
    media = getattr(measured, "media", {})
    for name, values in items.items():
        _add(counts, family_of(name, source_ext, text_ext), values[2],
             measured=measured.get(name) if measured else None, registration_rel=name if initial else None,
             media=media.get(name))
    return compute_needs(counts, None, mode="register", dim=dim, linked=linked, max_rows=max_rows)


def local_es_filesystem() -> Fs | None:
    mount, _ = _docker_mountpoints(es_only=True)
    return _fs_of_exact(mount) if mount else None


def _file_total(counts: dict) -> int:
    return sum(v[0] for v in counts["families"].values())


def compute_needs(total: dict, delta: dict | None, *, mode: str, dim: int, linked: bool = True,
                  es_actual: int | None = None, split_bytes: int = _LOG_BASE_BYTES, settled: bool = False,
                  rebuild_es: bool = False, max_rows: int | None = None) -> dict:
    """置き場ごとの必要量（バイト）。ES は取り込み中の最大（一時的な写しで膨らむ）。`settled=True` なら取り込みが終わって詰めた後。

    登録（初回）: 全原本ぶんを 1 組（作りかけを公開へ改名するだけで 2 組にはならない）。
    更新: 今使っている分は空きに含まれているので足さない。足すのは、追加・変更ぶんの新しい派生物
    （変換のキャッシュが派生物とリンクしていなければ全ぶん）・追加・変更ぶんの埋め込み・グラフ・OCR、
    ES は作り直し中に新旧 2 世代が並ぶので新しい 1 世代ぶん（今の実測が詰めた後の大きさなので、取り込み中の最大に直して比べる）。
    グラフは全体を新しい世代に書いてから古い世代を消すので、全ファイルぶん。
    """
    peak = 1.0 if settled else _ES_PEAK_FACTOR
    if mode == "register" or delta is None:
        need = _family_needs(total, dim, max_rows)
        copies = need.pop("cache_copy")
        if not linked:
            need["derived"] += copies
        need["es"] *= peak
        need["neo4j"] += _NEO4J_FIXED_INITIAL
        need["logs"] = _logs_need(_file_total(total), split_bytes)
        need["tmp"] = _tmp_need(total)
        return {k: int(math.ceil(v)) for k, v in need.items()}
    changed = _file_total(delta) + int(delta.get("removed") or 0)
    full = _family_needs(total, dim, max_rows)
    part = _family_needs(delta, dim, max_rows)
    need = {
        # 未変更分のキャッシュは使用済み。公開用の全件と新しく保存する分だけを足す。
        "derived": part["derived"] if linked else full["derived"] + part["cache_copy"],
        # 見積もり時はキャッシュを全件照合しないため、再索引では全件不足の場合を見込む。
        "embed": full["embed"] if rebuild_es else part["embed"],
        "es": max(full["es"], float(es_actual or 0)) * peak if changed or rebuild_es else 0.0,
        "neo4j": full["neo4j"] + _NEO4J_FIXED_UPDATE if changed else 0.0,
        "ocr": part["ocr"],
        "logs": _logs_need(_file_total(total) if rebuild_es else changed, split_bytes) if changed or rebuild_es else 0.0,
        "tmp": _tmp_need(delta) if changed else 0.0,
    }
    return {k: int(math.ceil(v)) for k, v in need.items()}


# ---- 置き場とファイルシステム ----

@dataclass
class Fs:
    key: tuple | None
    free: int = 0
    total: int = 0
    reason: str | None = None   # key が None（確かめられない）ときの理由


def _existing_ancestor(path: Path) -> Path | None:
    p = Path(path)
    for _ in range(64):
        try:
            os.stat(p)
            return p
        except OSError:
            if p.parent == p:
                return None
            p = p.parent
    return None


def fs_of(path: Path) -> Fs:
    """`path`（無ければ最も近い親）が乗るファイルシステムと空き。同じ `st_dev` は同じ置き場として合算する。"""
    anc = _existing_ancestor(path)
    if anc is None:
        return Fs(None, reason="場所が見つかりません")
    try:
        du = shutil.disk_usage(anc)
        return Fs(("dev", os.stat(anc).st_dev), du.free, du.total)
    except OSError:
        return Fs(None, reason="空きを読めません")


def _compose_project() -> str:
    return os.environ.get("COMPOSE_PROJECT_NAME") or "sherpa-mvp"


def _docker_mountpoints(*, es_only=False) -> tuple[str | None, str | None]:
    """同じローカルデーモンで公開ポートとボリュームを確認し、照会全体で期限を共有する。"""
    if os.environ.get("DOCKER_HOST") or os.environ.get("DOCKER_CONTEXT"):
        return None, None
    docker = ["docker", "--context", "default"]
    project = _compose_project()
    es, neo = f"{project}_es", f"{project}_neo4j"
    volumes = [] if es_only else [neo]
    deadline = time.monotonic() + 5
    try:
        if not os.environ.get("ES_URL"):
            port = os.environ.get("SHERPA_ES_PORT") or "9200"
            ports = subprocess.run(
                [*docker, "ps", "--filter", f"volume={es}",
                 "--filter", f"label=com.docker.compose.project={project}",
                 "--filter", "label=com.docker.compose.service=elasticsearch", "--format", "{{.Ports}}"],
                capture_output=True, text=True, timeout=5, check=False)
            if not ports.returncode and f"127.0.0.1:{port}->9200/tcp" in ports.stdout.strip().split(", "):
                volumes.append(es)
        remaining = deadline - time.monotonic()
        if not volumes or remaining <= 0:
            return None, None
        fmt = "{{.Name}}\t{{.Mountpoint}}"
        if not es_only:
            fmt = '{{if and (eq .Driver "local") (not .Options)}}' + fmt + "{{end}}"
        result = subprocess.run([*docker, "volume", "inspect", "--format", fmt, *volumes],
                                capture_output=True, text=True, timeout=remaining, check=False)
        if result.returncode:
            return None, None
    except (OSError, subprocess.SubprocessError):
        return None, None
    mounts = {}
    for line in result.stdout.splitlines():
        name, _, path = line.partition("\t")
        if name in volumes and path.startswith("/"):
            mounts[name] = path
    return mounts.get(es), mounts.get(neo)


def _fs_of_exact(path: str) -> Fs | None:
    """ホストから実際に読めるパスだけ（親へはさかのぼらない＝別の場所の空きを返さない）。"""
    try:
        du = shutil.disk_usage(path)
        return Fs(("dev", os.stat(path).st_dev), du.free, du.total)
    except OSError:
        return None


def docker_filesystems() -> tuple[Fs, Fs]:
    """`(ES, Neo4j)` が乗るファイルシステム。読めない・分からないときは理由つきの未確認にする（推測で足りるとしない）。"""
    es_mp, neo_mp = _docker_mountpoints()
    es_fs = _fs_of_exact(es_mp) if es_mp else None
    if es_fs is None:
        st = indices.fs_stats()
        es_fs = Fs(("es",), st["free"], st["total"]) if st else Fs(None, reason="全文検索の仕組みに問い合わせられません")
    neo_fs = _fs_of_exact(neo_mp) if neo_mp else None
    if neo_fs is None:
        # 双方ともホストから読めず、オプションなしの local ボリュームが標準配置のときだけ共有と見積もる。
        project = _compose_project()
        if (es_fs.key == ("es",) and neo_mp and es_mp
                and Path(es_mp).parts[-3:] == ("volumes", f"{project}_es", "_data")
                and Path(neo_mp) == Path(es_mp).parent.parent / f"{project}_neo4j" / "_data"):
            neo_fs = Fs(es_fs.key, es_fs.free, es_fs.total)
        else:
            neo_fs = Fs(None, reason="データの保管場所を読めません")
    return es_fs, neo_fs


def place_filesystems(world_id: str) -> dict[str, Fs]:
    es_fs, neo_fs = docker_filesystems()
    obs = worlds.observation_base_dir()
    return {
        "derived": fs_of(worlds.derived_dir(world_id)),
        "embed": fs_of(worlds.semantic_dir(world_id)),
        "ocr": fs_of(obs),
        "logs": fs_of(log_setup.run_dir()),
        "tmp": fs_of(Path(tempfile.gettempdir())),
        "es": es_fs,
        "neo4j": neo_fs,
    }


def initial_cache_linked() -> bool:
    """初回の md・rag・ir と変換キャッシュは派生領域の兄弟。原本には触れない。"""
    root = worlds.derived_dir("_new").parent
    if not root.is_dir():
        return False
    try:
        with tempfile.TemporaryDirectory(dir=root, prefix=".link-check-") as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.touch(exist_ok=False)
            os.link(src, dst)
            return src.samefile(dst)
    except OSError:
        # 共有を確認できない場合も容量の見積もりを続け、複製の分を含める。
        _log.debug("変換キャッシュのハードリンクを確認できません", exc_info=True)
        return False


def conv_cache_linked(world_id: str, sample: int = 20) -> bool:
    """変換のキャッシュが派生物とハードリンクで実体を共有しているか（公開中の rag の数ファイルを見て、過半数が 2 以上なら共有）。
    キャッシュが無い・読めないときは共有していない側（全ぶんの新しい組が要る）に倒す。
    """
    rag = worlds.derived_rag_dir(world_id)
    links: list[int] = []
    try:
        for dp, _dn, fns in os.walk(rag):
            for f in fns:
                links.append(os.stat(os.path.join(dp, f)).st_nlink)
                if len(links) >= sample:
                    break
            if len(links) >= sample:
                break
    except OSError:
        return False
    return bool(links) and sum(1 for n in links if n >= 2) * 2 > len(links)


# ---- 判定 ----

def fmt_bytes(n: int, *, short: bool = False) -> str:
    """必要量は切り上げ、不足時の空きは端数があれば上限未満と示す。"""
    if n >= GIB:
        whole, tenth = divmod((n * 10 + GIB - 1) // GIB, 10)
        value = f"{whole}.{tenth}" if tenth else str(whole)
        return f"{value}GiB" + ("未満" if short and n * 10 % GIB else "")
    mib = 1024 ** 2
    return f"{(n + mib - 1) // mib}MiB" + ("未満" if short and n % mib else "")


def judge(need: int, free: int) -> str:
    if free < need:
        return "short"
    if free < need * TIGHT_FACTOR:
        return "tight"
    return "ok"


def _check_es_placement(lines, needs, fss, *, registration=False):
    """ES の空きだけが分かる場合、同じディスクだと足りない組み合わせを明示する。"""
    if fss["es"].key != ("es",):
        return
    es = next((line for line in lines if "es" in line["places"]), None)
    if es is None or es["status"] == "short":
        return
    for line in lines:
        if line is es or line["free_bytes"] is None or line["status"] == "short":
            continue
        combined = es["need_bytes"] + sum(needs[p] for p in line["places"])
        status = judge(combined, min(es["free_bytes"], line["free_bytes"]))
        if status == "short":
            reason = f"{line['label']}と同じディスクか確認できません。同じ場合は約{fmt_bytes(combined)}必要で、空きが不足します"
            es.update(status="unknown", reason=reason, text=f"{es['label']}: {reason}")
            return
        total = es["total_bytes"]
        growth = sum(needs[p] for p in es["places"] + line["places"])
        if not registration and total and (total - es["free_bytes"] + growth) / total >= ES_WATERMARK and es["status"] == "ok":
            note = f"{line['label']}と同じディスクの場合は使用率が9割以上になる見込みです"
            es.update(status="tight", text=f"{es['label']}: {note}")
        elif status == "tight" and es["status"] == "ok":
            note = f"{line['label']}と同じディスクの場合は約{fmt_bytes(combined)}必要で、余裕が少ない見込みです"
            es.update(status="tight", text=f"{es['label']}: {note}")


def assess(needs: dict, fss: dict[str, Fs], es_settled: int | None = None, es_old: int | None = None,
           *, es_write: bool = False, registration: bool = False) -> dict:
    """置き場ごとの必要量（ES は取り込み中の最大）を、同じファイルシステム同士で合算して空きと比べる。
    ES の置き場は実行時の確かめと同じ `es_publish.space_need`（`es_old`＝今の索引の大きさ）で、埋め込みキャッシュだけの置き場は
    増分に途中で止める下限を足して見る。`es_settled` は ES が取り込みの終わりに詰まった後の大きさ（画面に添えるだけで判定には使わない）。
    """
    if es_write and "es" not in needs:
        needs = {**needs, "es": 0}
    groups: dict = {}
    for place in PLACES:
        if place not in needs:
            continue
        fs = fss[place]
        key = fs.key if fs.key is not None else ("unknown", place)
        g = groups.setdefault(key, {"fs": fs, "places": []})
        if fs.free < g["fs"].free:
            g["fs"] = fs
        g["places"].append(place)
    lines = []
    for g in groups.values():
        fs: Fs = g["fs"]
        places = [p for p in g["places"] if needs.get(p, 0) > 0 or (es_write and p == "es")]
        if not places:
            continue
        grow = sum(needs[p] for p in places)
        need = grow
        reserve = es_publish.MIN_FREE_BYTES
        if "es" in places:
            need = es_publish.space_need(es_old or 0, needs["es"], other_bytes=grow - needs["es"])
            es_total = fss["es"].total or max((fss[p].total or 0) for p in g["places"])
            if registration and es_total:
                # 配布版のESが高水位に達する前に余裕を残す。巨大な装置では既定の上限を使う。
                reserve = max(reserve, min(es_total // 10 + 1, 150 * GIB))
                need = max(need, grow + reserve)
        elif "embed" in places:
            need = grow + es_publish.MIN_FREE_BYTES
        names = "・".join(PLACE_LABELS[p] for p in places)
        if fs.key is None:
            lines.append({"status": "unknown", "label": names, "need_bytes": need, "free_bytes": None,
                          "total_bytes": None, "reason": fs.reason, "places": places,
                          "text": f"{names}: 空きを確かめられません（必要な空きは約{fmt_bytes(need)}。{fs.reason}）"})
            continue
        status = judge(need, fs.free)
        note = ""
        if need > grow:
            note = f"。途中で止めないための空き {fmt_bytes(reserve)} を含みます"
        if not registration and status == "ok" and "es" in places and fs.total and (fs.total - fs.free + grow) / fs.total >= ES_WATERMARK:
            status = "tight"
            note += "。全文検索は使用率が9割を超えると新しい索引を作れなくなります"
        if "es" in places and es_settled:
            note += f"。全文検索の索引は取り込みが終わると約{fmt_bytes(es_settled)}に詰まります"
        verdict = {"ok": "足ります", "tight": "余裕が少ない見込みです", "short": "足りない見込みです"}[status]
        if status == "short" and need - fs.free < 1024 ** 2:
            verdict += f"。{need - fs.free:,}バイト不足"
        lines.append({"status": status, "label": names, "need_bytes": need, "free_bytes": fs.free,
                      "total_bytes": fs.total, "reason": None, "places": places,
                      "text": f"{names}: 取り込みに必要な空き（取り込み中の最大）約{fmt_bytes(need)}／今の空き {fmt_bytes(fs.free, short=status == 'short')}"
                              f"（{verdict}）{note}"})
    _check_es_placement(lines, needs, fss, registration=registration)
    lines.sort(key=lambda x: -STATUS_ORDER[x["status"]])
    worst = lines[0]["status"] if lines else "ok"
    return {"status": worst, "lines": lines, "need_bytes": sum(needs.values())}


# ---- 実行（背景で数えて結果を取りに来る形） ----

@dataclass
class _Job:
    root: str
    world_id: str | None
    mode: str
    state: str = "counting"
    scanned: int = 0
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    deferred: dict | None = None


_JOBS: dict[str, _Job] = {}
_LOCK = threading.Lock()


def fill_needs(world_id: str, missing: int, dim: int) -> dict | None:
    """選択中の索引の不足分だけを見積もる。旧版の占有分は既に空きから引かれている。"""
    from .es import base as es_base

    if type(dim) is not int or dim <= 0:
        return None
    stats = es_base._req("GET", f"/{es_base._index(world_id)}/_stats/docs,store", timeout=3)
    if not indices.complete_response(stats):
        return None
    primary = stats["_all"]["primaries"]
    count, size = primary["docs"]["count"], primary["store"]["size_in_bytes"]
    if type(count) is not int or count < missing or type(size) is not int or size <= 0:
        return None
    # 部分更新でも断片の本文を書き直す。
    rewritten = size * missing / count
    return {
        "es": math.ceil((rewritten + missing * dim * _ES_VECTOR_BYTES_PER_DIM) * _ES_PEAK_FACTOR),
        "embed": missing * _cache_row_bytes(dim),
    }


def estimate_fill(world_id: str) -> dict:
    """公開中の不足分を補う追加容量。原本を走査せず、埋め込み先にも問い合わせない。"""
    from .es import base as es_base, missing_vectors
    from .publication import answers, binding

    unknown = {"state": "ready", "mode": "fill", "status": "unknown", "lines": []}
    try:
        with answers.live_read(world_id):
            if not binding.current(world_id):
                return unknown
            missing = missing_vectors.count_missing_vectors(world_id)
            if missing is None:
                return unknown
            if not missing:
                # 旧索引に vector_status がない場合も term は 0 件を返す。
                mapping = es_base._req("GET", f"/{es_base._index(world_id)}/_mapping", timeout=3)
                if not isinstance(mapping, dict) or len(mapping) != 1:
                    return unknown
                fields = next(iter(mapping.values()))["mappings"]["properties"]
                if fields.get("vector_status", {}).get("type") != "keyword":
                    return unknown
                return {**unknown, "status": "ok", "missing": 0, "needs": {}, "need_bytes": 0}
            dim = (indices._index_meta(world_id) or {}).get("dim")
            needs = fill_needs(world_id, missing, dim)
            if needs is None:
                return unknown
            cache = worlds.semantic_dir(world_id)
        fss = {"es": docker_filesystems()[0], "embed": fs_of(cache)}
        return {**assess(needs, fss), "state": "ready", "mode": "fill", "missing": missing, "needs": needs}
    except Exception:
        _log.warning("disk_estimate: 埋め込みの不足分を確認できません", exc_info=True)
        return unknown


def estimate_now(root: str, world_id: str | None, *, job=None, progress=None, deadline: float | None = None) -> dict:
    """原本を数えて見積もりを作る（同期）。DB・ES・Docker・ディスクの外部境界はここから呼ぶ。"""
    mode = "update" if world_id else "register"
    manifest = None
    if world_id:
        row = store.get_world(world_id) or {}
        manifest = row.get("last_manifest") or {}
    total, delta = count_sources(root, manifest=manifest, deadline=deadline, progress=progress)
    if world_id:
        from .publication import binding, state
        with binding.select(world_id, (state.read(world_id) or {}).get("live")):
            return _estimate(total, delta, world_id, mode, place_filesystems(world_id), last_sig=row.get("last_sig"))
    fss = place_filesystems("_new")
    res = _estimate(total, delta, world_id, mode, fss)
    if job is not None:
        job.deferred = _estimate(total, delta, world_id, mode, fss, without_vectors=True)
    return res


def _preview_rebuild(world_id, last_sig, *, same_files):
    """再索引、派生の再生成、変換方式の変更に伴う全体更新の要否。複数の版が同時に変わることもある。"""
    from .es import freshness
    from .ingest.derived import sigs

    meta, failed = indices._index_meta_read(world_id, timeout=2)
    if failed or not meta:
        return True, True, True
    arms = freshness._arms_config_sig()
    if arms is None:
        return None, True, True
    if meta.get("arms_sig") != arms:
        return True, True, True
    if meta.get("human_md_sig") != sigs._current_human_md_sig():
        return True, True, False
    drift = freshness.version_drift(world_id, meta, preview=True)
    if drift == "unconfirmed":
        return None, False, False
    if not last_sig or meta.get("content_sig") != last_sig or drift:
        return True, False, False
    count = indices.count(world_id)
    if count is None:
        return None, False, False
    stamped = meta.get("doc_count")
    if not same_files:  # 部分更新は件数の印がない索引も全体再構築に戻す（partial._decide）。
        return count != stamped, False, False
    rebuild = (not count and stamped != 0) or (stamped is not None and count != stamped)
    return rebuild, False, False


def _estimate(total, delta, world_id, mode, fss, *, without_vectors=False, last_sig=None):
    # 更新の足場: 今の ES の実測・キャッシュのリンク状況
    changed = _file_total(delta) if world_id else None
    removed = int(delta.get("removed") or 0) if world_id else 0
    same_files = bool(world_id) and not changed and not removed
    # 部分更新でも版が変われば全体を作り直す。全件が変更対象なら既に全件分を見込んでいる。
    rebuild, regenerate, full_update = False, False, False
    if same_files or (world_id and changed < _file_total(total)):
        rebuild, regenerate, full_update = _preview_rebuild(world_id, last_sig, same_files=same_files)
    rebuild_es = rebuild is not False
    es_write = bool(world_id) and (not same_files or rebuild_es)
    if es_write:
        names = indices._concrete_indices(world_id)
        es_actual = None if names is None else indices._store_bytes(names) if names else 0
    else:
        es_actual = None
    linked = (not regenerate and conv_cache_linked(world_id)) if world_id else initial_cache_linked()
    dim, dim_known = (0, True) if without_vectors else disk_estimate_dim.embed_dim(world_id)
    max_rows = None
    if dim:   # 既存は索引を作ったときの行数、新規登録は今の設定の行数
        max_rows = (table_rows.for_world(world_id) if world_id
                    else embed_config.effective_embed_table_max_rows(store.get_system_settings()))
    split_bytes = log_files.read_policy(log_setup.run_dir())["log_max_mb"] * log_files.MIB
    changes = total if full_update else delta if world_id else None
    needs = compute_needs(total, changes, mode=mode, dim=dim, linked=linked,
                          es_actual=es_actual, rebuild_es=rebuild_es, split_bytes=split_bytes, max_rows=max_rows)
    settled = compute_needs(total, changes, mode=mode, dim=dim, linked=linked,
                            es_actual=es_actual, rebuild_es=rebuild_es, split_bytes=split_bytes, settled=True,
                            max_rows=max_rows)
    needs = registration_cache_needs(needs, world_id or None, dim)
    if rebuild is None:
        fss = {**fss, "es": Fs(None, reason="索引の再構築が必要か確認できません")}
    elif es_write and es_actual is None:
        fss = {**fss, "es": Fs(None, reason="既存索引の容量を確認できません")}
    if world_id and needs["embed"]:
        from .es import embed_cache

        # 1 行の大きさは、f32 も含めて `registration_cache_needs` で直してある。
        if embed_cache._embed_cache_kind(embed_cache._embed_cache_db_path(world_id)) == "json":
            fss = {**fss, "embed": Fs(None, reason="旧形式の埋め込みキャッシュの増加量を確認できません")}
    # 空の索引に置き換える場合も、実行時には書き込み前に空きの下限を確認する。
    res = assess(needs, fss, es_settled=settled["es"], es_old=es_actual,
                 es_write=es_write or (not world_id and _file_total(total) > 0), registration=not world_id)
    if not dim_known and needs["embed"]:
        for line in res["lines"]:
            if {"es", "embed"}.intersection(line["places"]):
                line["text"] += "。埋め込みの次元を確認できないため、最大の次元で見積もっています"
    ocr_unknown = ocr_unknown_files(total if changes is None else changes)
    if ocr_unknown:
        for line in res["lines"]:
            if {"es", "embed", "ocr"}.intersection(line["places"]):
                line["text"] += f"。{ocr_unknown:,}件の資料は画像の数が分からず、文字読み取りで増える分を含んでいません"
    res["es_settled_bytes"] = settled["es"]
    res.update({
        "mode": mode,
        "files": _file_total(total),
        "bytes": sum(v[1] for v in total["families"].values()),
        "changed_files": changed,
        "needs": needs,
        "unchanged": same_files and not rebuild_es,
        "embed_dim_known": dim_known,  # 偽のとき、ベクトルの分は最大側の次元で見た概算
    })
    return res


def _job_key(root: str, world_id: str | None) -> str:
    """公開先や登録時の割り当てが変わったら、前の見積もりを使わない。"""
    from .publication import binding, state
    live = (state.read(world_id) or {}).get("live") if world_id else None
    return binding.fingerprint([world_id, root, live, store.get_system_settings()])


def _run(job_key: str) -> None:
    job = _JOBS[job_key]
    try:
        res = estimate_now(job.root, job.world_id, job=job, deadline=time.monotonic() + _WALK_DEADLINE_SEC,
                           progress=lambda n: setattr(job, "scanned", n))
        if job_key != _job_key(job.root, job.world_id):
            with _LOCK:
                if _JOBS.get(job_key) is job:
                    del _JOBS[job_key]
            return
        job.result, job.state = res, "ready"
    except Exception as e:
        _log.warning("disk_estimate: 見積もりに失敗しました root=%s (%s)", job.root, e.__class__.__name__,
                     exc_info=True)
        job.error, job.state = e.__class__.__name__, "failed"
    finally:
        job.finished = time.monotonic()


def _snapshot(job: _Job, without_vectors: bool) -> dict:
    out = {"state": job.state, "mode": job.mode, "scanned": job.scanned}
    if job.state == "ready":
        out.update((job.deferred if without_vectors else job.result) or {})
    elif job.state == "failed":
        out["message"] = "必要な空きを見積もれませんでした。取り込みはそのまま始められます"
    return out


def request_estimate(root: str, world_id: str | None, *, without_vectors: bool = False) -> dict:
    """見積もりを始める（同じ場所を数え中ならそれに合流・数えている場所が `_MAX_RUNNING` あれば始めずに「数え中」を返す）。
    数え終えていればその結果を返す。何度呼んでもよい。"""
    try:
        key = _job_key(root, world_id)
    except Exception:
        return {"state": "failed", "message": "見積もりに必要な設定を確認できませんでした"}
    now = time.monotonic()
    with _LOCK:
        for k in [k for k, j in _JOBS.items() if j.finished and now - j.finished > _RESULT_TTL_SEC]:
            _JOBS.pop(k, None)
        job = _JOBS.get(key)
        if job is not None and job.finished and (
                now - job.finished > _RESULT_TTL_SEC or (job.state == "failed" and now - job.finished > _FAILED_RETRY_SEC)):
            job = None
        if job is not None and not job.finished and now - job.started > _WALK_DEADLINE_SEC + _STUCK_GRACE_SEC:
            job = None   # 1 回のシステムコールで止まった走査（応答しないマウント先）には合流し続けない
        if job is None:
            mode = "update" if world_id else "register"
            if sum(not j.finished and now - j.started <= _WALK_DEADLINE_SEC + _STUCK_GRACE_SEC for j in _JOBS.values()) >= _MAX_RUNNING:
                return {"state": "counting", "mode": mode, "scanned": 0}
            job = _JOBS[key] = _Job(root=root, world_id=world_id, mode=mode)
            threading.Thread(target=_run, args=(key,), name="disk-estimate", daemon=True).start()
        return _snapshot(job, without_vectors and not world_id)


def latest(root: str, world_id: str | None, *, without_vectors: bool = False) -> dict | None:
    """直近に数え終えた結果（無ければ None）。取り込みを始めたときのログ用。"""
    try:
        key = _job_key(root, world_id)
    except Exception:
        return None
    with _LOCK:
        job = _JOBS.get(key)
        if job is None or job.state != "ready" or not job.finished or time.monotonic() - job.finished > _RESULT_TTL_SEC:
            return None
        return job.deferred if without_vectors and not world_id else job.result


def log_start(op: str, root: str, world_id: str | None, *, without_vectors: bool = False) -> None:
    """取り込みを始めたときの 1 行ログ。見積もりが無い・読めないときもその旨を残す。警告つきで始めたなら WARNING。"""
    try:
        res = latest(root, world_id, without_vectors=without_vectors)
        if res is None:
            _log.info("disk_estimate: 取り込み開始 op=%s world=%s 見積もりなし", op, world_id)
            return
        free = [ln for ln in res["lines"] if ln["free_bytes"] is not None]
        parts = " / ".join(
            f"{'+'.join(ln['places'])}:必要{fmt_bytes(ln['need_bytes'])}・空き"
            f"{fmt_bytes(ln['free_bytes']) if ln['free_bytes'] is not None else '不明'}・{ln['status']}"
            for ln in res["lines"])
        level = logging.WARNING if res["status"] in ("short", "tight") else logging.INFO
        _log.log(level, "disk_estimate: 取り込み開始 op=%s world=%s 判定=%s 必要=%s 空き確認=%d か所 %s",
                 op, world_id, res["status"], fmt_bytes(res["need_bytes"]), len(free), parts)
    except Exception:
        _log.debug("disk_estimate: 開始ログを出せませんでした", exc_info=True)
