"""PDF の抽出を行う子と親の受け渡し（JSON と決まった名前のファイル）。

子は信頼できない PDF を読むため、親は子の出力を pickle で復元しない。組み直す型は `evidence_ir` の dataclass だけ。
設計: docs/design/rag.md「人向け MD と RAG 正本の作り分け（マージの実際）」
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path

_RESULT = "result.json"
_EVIDENCE = "evidence.gz"
_CHUNKS = "chunks.gz"
_CONTEXT = "context.gz"
_TAG = "$"
_PLAIN_FIELDS = ("arm_name", "guard_ok", "assets_ready", "max_rss_kb", "elapsed_ms", "pdf_encrypted")


class PdfChildError(RuntimeError):
    """子が PDF の中身を処理できずに返した失敗。"""


def child_error(name: str) -> PdfChildError:
    """子の例外を、失敗の知らせに残るクラス名を保って組み直す。"""
    cls = type(name, (PdfChildError,), {}) if name.isidentifier() else PdfChildError
    return cls(name)


def encode(value):
    """JSON にできる形へ写す。dataclass・タプル・文字列以外の鍵を持つ辞書には印を付ける。"""
    from . import evidence_ir
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    cls = type(value)
    if dataclasses.is_dataclass(cls) and getattr(evidence_ir, cls.__name__, None) is cls:
        return {_TAG: cls.__name__, "v": {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(cls)}}
    if isinstance(value, tuple):
        return {_TAG: "tuple", "v": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        if _TAG not in value and all(isinstance(k, str) for k in value):
            return {k: encode(v) for k, v in value.items()}
        return {_TAG: "dict", "v": [[encode(k), encode(v)] for k, v in value.items()]}
    raise TypeError(f"受け渡せない型です: {cls.__name__}")


def decode(value):
    """`encode` の逆。`evidence_ir` の dataclass 以外のクラスは組み立てない。"""
    from . import evidence_ir
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    tag = value.get(_TAG)
    if tag is None:
        return {k: decode(v) for k, v in value.items()}
    body = value["v"]
    if tag == "tuple":
        return tuple(decode(v) for v in body)
    if tag == "dict":
        return {decode(k): decode(v) for k, v in body}
    cls = getattr(evidence_ir, tag, None)
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise ValueError("受け渡しの型が想定外です")
    if set(body) != {f.name for f in dataclasses.fields(cls)}:
        raise ValueError("受け渡しの項目が想定外です")
    restored = object.__new__(cls)
    for name, item in body.items():
        object.__setattr__(restored, name, decode(item))
    return restored


def save(work: Path, got) -> None:
    """子で動く。`Prefetched` を作業フォルダへ書く（素材は `work` の下に、移す先と同じ名前で書き済み）。"""
    result, rendered = got.result, got.rendered
    payload = {name: getattr(got, name) for name in _PLAIN_FIELDS}
    payload.update(
        source_stat=encode(got.source_stat), partial=encode(got.partial), pdf_quality=encode(got.pdf_quality),
        evidence=encode(got.evidence),
        evidence_error=type(got.evidence_error).__name__ if got.evidence_error is not None else None,
        result=None if result is None else {
            "md": result.md, "method": result.method, "confidence": result.confidence, "notes": list(result.notes)},
        rendered=None if rendered is None else {
            "markdown": rendered.markdown, "figure_drops": encode(rendered.figure_drops)})
    if rendered is not None:
        (work / _EVIDENCE).write_bytes(rendered.evidence_gz)
        (work / _CHUNKS).write_bytes(rendered.chunks_gz)
        (work / _CONTEXT).write_bytes(rendered.context_gz)
    (work / _RESULT).write_text(json.dumps(payload), encoding="ascii")


def _read(path: Path) -> bytes:
    with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        return f.read()


def load(work: Path, assets_dir: Path | None):
    """親で動く。作業フォルダの結果を `Prefetched` に組み直し、最後に素材を `assets_dir` へ移す。"""
    from .arms import ArmResult
    from .md_prefetch import Prefetched, Rendered

    payload = json.loads(_read(work / _RESULT))
    result, rendered, error = payload["result"], payload["rendered"], payload["evidence_error"]
    got = Prefetched(
        result=None if result is None else ArmResult(
            md=result["md"], method=result["method"], confidence=result["confidence"], notes=list(result["notes"])),
        has_document=False,
        partial=decode(payload["partial"]),
        evidence=decode(payload["evidence"]),
        source_stat=decode(payload["source_stat"]),
        pdf_quality=decode(payload["pdf_quality"]),
        evidence_error=child_error(error) if error is not None else None,
        **{name: payload[name] for name in _PLAIN_FIELDS})
    if rendered is not None:
        got.rendered = Rendered(
            _read(work / _EVIDENCE), rendered["markdown"], _read(work / _CHUNKS),
            decode(rendered["figure_drops"]), str(assets_dir), _read(work / _CONTEXT))
    if got.assets_ready and assets_dir is not None:
        _deliver_assets(work / assets_dir.name, assets_dir)
    return got


def _deliver_assets(src: Path, dest: Path) -> None:
    """素材を公開前の置き場へ移す。`dest` に既にあるほかのファイルは残す（直接書いていたときと同じ）。"""
    if not os.path.lexists(src):
        return
    if src.is_symlink() or any(
            os.path.islink(os.path.join(root, name)) for root, dirs, files in os.walk(src) for name in (*dirs, *files)):
        raise ValueError("素材にシンボリックリンクが含まれています")
    if not dest.exists():
        os.replace(src, dest)
        return
    for entry in list(src.iterdir()):
        target = dest / entry.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        os.replace(entry, target)
