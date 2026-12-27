"""公開済みの OCR の結果を、原本・証跡・公開のハッシュと照らしてから、ページ・画像ごとの検索用の断片にする。
grep 用の平文（`ocr_text`）には触れない。読むだけで、書き込み・送信・本文のログ出力はしない。
設計: docs/design/rag.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import derived_generation, evidence_ir, ocr_publish, ocr_router, ocr_text, text_kind
from .. import path_rules, safe_open
from ..canonical_json import stable_id
from ..store import ocr_documents


CHUNK_MAX_CHARS = 1000      # 文字の多いページを 1 本のベクトルに潰さないための上限
_PUBLICATION_KEYS = ("change_seq", "published_seq", "published_hash", "source_content_hash")
# OCR は空白や改行の位置がぶれるので、空白を除いて大文字にそろえた文字列へ当てる
_PRIVATE_KEY_RE = re.compile(r"BEGIN[A-Z]*PRIVATEKEY|PRIVATEKEY-{2,}")


class OCRChunkVerificationError(RuntimeError):
    """公開済みの OCR の結果を今の原本・証跡と確かめられなかった。`reason` は理由コードで、本文とパスは含めない。"""

    def __init__(self, reason: str):
        super().__init__(f"OCR chunk verification failed: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class _Section:
    """画像（またはページの描画）1 つから読めた文字と、その出典。"""

    order: tuple
    page: int | None
    image: str | None
    image_id: str
    digest: str
    lines: tuple[str, ...]


def build_chunks(world: str, source_rel_path: str, *, body_texts: Iterable[str] = ()) -> list[dict[str, Any]]:
    """文書 1 件の検索用の断片（`text`・`page`・`image`・`chunk_id`・`publication_hash`）を返す。

    `page` は PDF の物理ページ（1 始まり）、`image` は画像の資産の相対パス（ページの描画なら None）。
    `body_texts`（本文の断片）と丸ごと同じ文字の画像・断片は返さない。
    秘匿名・管理者の除外・OCR の公開が今の中身でまだの文書は空。確認できなければ `OCRChunkVerificationError`、
    DB の障害はその例外のまま。
    守ること: 利用者ごとの範囲と外部への送信の許可は、呼び出し側が確かめる（ここでは見ない）。
    """
    if isinstance(body_texts, str):
        raise TypeError("body_texts must be an iterable of texts")
    rel = ocr_router._safe_relative(source_rel_path)
    if text_kind.is_sensitive_doc_id(rel) or path_rules.rules_for(world).excluded(rel):
        return []
    state = ocr_documents.publication_state(world, rel)
    if not _is_published(state):
        return []
    sections = _sections(_verified_rows(world, rel, state))
    if not sections:
        return []
    bodies = {_text_key(text) for text in body_texts}
    return [chunk for section in sections if _text_key("\n".join(section.lines)) not in bodies
            for chunk in _section_chunks(rel, section, str(state["published_hash"])) if _text_key(chunk["text"]) not in bodies]


def _is_published(state: dict[str, Any] | None) -> bool:
    return state is not None and bool(state["published_hash"]) and state["published_seq"] == state["change_seq"]


def _still_published(world: str, rel: str, state: dict[str, Any]) -> bool:
    """公開の記録を読み直す。同じなら True、公開待ちに戻っていれば False、別の公開に替わっていれば例外。"""
    latest = ocr_documents.publication_state(world, rel)
    if not _is_published(latest):
        return False
    if any(latest[key] != state[key] for key in (*_PUBLICATION_KEYS, "engine_profile_hash")):
        raise OCRChunkVerificationError("publication_changed")
    return True


def _verified_rows(world: str, rel: str, state: dict[str, Any]) -> list[dict[str, Any]]:
    """今の原本・証跡・公開のハッシュと合うと確かめた仕事の行。確かめる間に公開待ちへ戻った文書は空。"""
    material = ocr_documents.publication_material(world, rel, engine_profile_hash=state["engine_profile_hash"])
    try:
        if material is None or any(material[key] != state[key] for key in _PUBLICATION_KEYS):
            raise OCRChunkVerificationError("publication_changed")
        rows = _checked_rows(world, rel, material)
    except OCRChunkVerificationError:
        # 仕事の行は公開の lock の外でも変わる。公開待ちに戻っただけなら、壊れではなく未完了
        if not _still_published(world, rel, state):
            return []
        raise
    return rows if _still_published(world, rel, state) else []


def _checked_rows(world: str, rel: str, material: dict[str, Any]) -> list[dict[str, Any]]:
    # ① 公開のハッシュ ② 原本と証跡 ③ 証跡と公開の記録 ④ 観測と証跡 ⑤ 観測と振り分け
    rows = material["rows"]
    if ocr_text.publication_hash(rows) != material["published_hash"]:
        raise OCRChunkVerificationError("publication_hash_mismatch")
    if not rows:
        return []
    ir = _read_evidence(world, rel)
    if _source_content_hash(world, rel) != ir.source.content_hash:
        raise OCRChunkVerificationError("source_content_mismatch")
    if ir.source.content_hash != material["source_content_hash"]:
        return []       # 原本と証跡は新しい中身でそろい、OCR だけが前の中身のまま＝新しい中身の OCR は未完了
    try:
        ocr_publish._observation_sets(rows, ir)
    except ValueError as exc:
        raise OCRChunkVerificationError("observation_mismatch") from exc
    if not all(_route_matches(row) for row in rows):
        raise OCRChunkVerificationError("route_mismatch")
    return rows


def _read_evidence(world: str, rel: str) -> evidence_ir.EvidenceIR:
    from .. import worlds
    root = Path(derived_generation.active_ir_dir(worlds.derived_dir(world)))
    path = root.joinpath(*PurePosixPath(rel + ".evidence.json").parts)
    if path.is_symlink() or not path.is_file():
        raise OCRChunkVerificationError("evidence_unavailable")
    try:
        return evidence_ir.read_json_file(path)
    except (OSError, ValueError) as exc:
        raise OCRChunkVerificationError("evidence_unreadable") from exc


def _source_content_hash(world: str, rel: str) -> str:
    """今の原本の中身のハッシュ。リンクは辿らず、読み取り専用で開く。"""
    from .. import worlds
    root = worlds.world_dir(world)
    if root is None:
        raise OCRChunkVerificationError("source_unavailable")
    try:
        with os.fdopen(safe_open.open_file_nofollow_walk(Path(root), PurePosixPath(rel).parts), "rb") as stream:
            before = _stat_key(stream.fileno())
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = _stat_key(stream.fileno())
    except (OSError, ValueError) as exc:
        raise OCRChunkVerificationError("source_unavailable") from exc
    if before != after:
        raise OCRChunkVerificationError("source_changed_while_reading")
    return "sha256:" + digest


def _stat_key(fd: int) -> tuple[int, int, int]:
    stat = os.fstat(fd)
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _route_matches(row: dict[str, Any]) -> bool:
    """出典に使う振り分けの入力と、観測が読んだ画像が同じものか。"""
    route, payload = row.get("route_input") or {}, row["result_payload"]
    inputs = payload["inputs"]
    if len(inputs) != 1:
        return False
    read = inputs[0]
    return ((read["input_id"], read["target_evidence_id"], read["input_kind"])
            == (route.get("route_input_id"), route.get("target_evidence_id"), route.get("input_kind"))
            and (read["input_kind"] == "page_render" or read["asset_sha256"] == route.get("asset_sha256")))


def _sections(rows: list[dict[str, Any]]) -> list[_Section]:
    """文字のある画像を出典の順に並べる。同じ画像で同じ文字なら、grep 用の平文と同じく 1 つにまとめ、最初の場所を出典にする。"""
    found: dict[tuple[str, tuple[str, ...]], _Section] = {}
    for row in rows:
        lines = _read_lines(row["result_payload"])
        if not lines or _has_private_key(lines):
            continue
        image_id, digest = ocr_text._image_of(row)
        location = ocr_text._location_of(row) or {}
        section = _Section(
            order=ocr_text._sort_key(location, image_id), page=location.get("page"),
            image=None if row["route_input"]["input_kind"] == "page_render" else image_id,
            image_id=image_id, digest=digest, lines=lines)
        known = found.get((digest, lines))
        if known is None or section.order < known.order:
            found[digest, lines] = section
    return sorted(found.values(), key=lambda item: (item.order, item.digest, item.lines))


def _read_lines(payload: dict[str, Any]) -> tuple[str, ...]:
    """画像から読んだ文字の行。要約・状態などモデルの解釈と、検索に使わない観測は入れない。"""
    return tuple(
        line for item in payload["observations"] if item["kind"] == "ocr_text" and item.get("searchable", True)
        for line in item["text"].splitlines() if line.strip())


def _has_private_key(lines: tuple[str, ...]) -> bool:
    return _PRIVATE_KEY_RE.search("".join(unicodedata.normalize("NFKC", "".join(lines)).upper().split())) is not None


def _section_chunks(rel: str, section: _Section, published_hash: str) -> list[dict[str, Any]]:
    """画像 1 つの断片。`chunk_id` は出典と文字だけで決め、ほかの画像の公開では変わらない。"""
    return [{
        "text": text, "page": section.page, "image": section.image,
        "chunk_id": stable_id("ocr-chunk", rel, section.page, section.image_id, section.digest, index, text),
        "publication_hash": published_hash,
    } for index, text in enumerate(_split(section.lines)) if any(char.isalnum() for char in text)]


def _split(lines: tuple[str, ...]) -> list[str]:
    """行の切れ目を優先して `CHUNK_MAX_CHARS` 以下に分ける。1 行で超える行だけ途中で切る。"""
    parts: list[str] = []
    current = ""
    for line in lines:
        for start in range(0, len(line), CHUNK_MAX_CHARS):
            piece = line[start:start + CHUNK_MAX_CHARS]
            joined = f"{current}\n{piece}" if current else piece
            if len(joined) > CHUNK_MAX_CHARS:
                parts.append(current)
                joined = piece
            current = joined
    return [*parts, current] if current else parts


def _text_key(text: str) -> bytes:
    """行の前後の空白と空行だけを無視して比べる鍵（大きな本文を持ち続けないようハッシュにする）。"""
    lines = (line.strip() for line in text.splitlines())
    return hashlib.sha256("\n".join(line for line in lines if line).encode("utf-8")).digest()
