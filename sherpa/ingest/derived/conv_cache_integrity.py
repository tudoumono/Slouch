"""変換結果キャッシュの枠が保存したときのままかの確認。

枠のメタに保存時の大きさ（`sizes`）があれば lstat だけで照合し、中身は読まない。
`sizes` の無い旧い枠は断片と rag.md だけを読んで確かめ、呼び出し元が `measure` の結果を書き足して次から lstat だけにする。
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from ... import json_io
from . import base

# 空の資料でも 0 バイトにはならない種別（人向けの `.md` と、圧縮前の版の断片は空がありうる）
_NEVER_EMPTY_SUFFIXES = (".md.meta.json", ".evidence.json", ".context.json", ".rag.md")
_CHUNK_ANCHOR_RE = re.compile(r"<!-- chunk:\S+ -->$")


class _Damage(Exception):
    """枠を使えない理由。"""


def sizes_of(content_dir: Path, files: list[str]) -> dict[str, int]:
    """保存した各ファイルの大きさ。"""
    return {name: os.lstat(content_dir / name).st_size for name in files}


def find_damage(meta: dict, content_dir: Path, rel: str, suffixes: tuple[str, ...]) -> str | None:
    """枠の中身が保存時と違う・枠の外を指すなら、その理由を返す（使ってよければ None）。"""
    try:
        _check_folders(content_dir, rel)
        if meta.get("sizes") is None:
            _check_unrecorded(meta, content_dir, rel, suffixes)
        else:
            _check_recorded(meta, content_dir, rel, suffixes)
    except _Damage as damage:
        return str(damage)
    except OSError as exc:
        return f"枠を確かめられません（{exc.__class__.__name__}）"
    return None


def measure(meta: dict, content_dir: Path, rel: str, suffixes: tuple[str, ...]) -> dict:
    """確かめ済みの旧い枠のメタへ書き足す `files`・`sizes`。測れなければ空（旧い枠のまま使う）。"""
    try:
        _check_folders(content_dir, rel)
        names, seen = _unrecorded_names(meta, content_dir, rel, suffixes), set()
        return {"files": names, "sizes": {name: _file_size(content_dir, name, seen) for name in names}}
    except (_Damage, OSError):
        return {}


def drop_links(content_dir: Path, tmp_dir: Path, rel: str) -> None:
    """保存がリンク先へ書かないよう、枠までの途中と枠のリンクを外す（リンク先の中身には触れない）。"""
    parents = list(content_dir.parents)[:rel.count("/")]
    for folder in (*reversed(parents), content_dir, tmp_dir):   # 外側から外す（内側からだとリンク先の中を消しうる）
        if folder.is_symlink():
            folder.unlink()


def _parts(name: object) -> list[str]:
    """枠の中の相対パスを区切る。絶対パス・`..` などは拒む。"""
    parts = name.split("/") if isinstance(name, str) else []
    if not parts or "\0" in name or any(part in ("", ".", "..") for part in parts):
        raise _Damage(f"パスが不正です: {name!r}")
    return parts


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _check_folder(path: Path) -> None:
    found = _lstat(path)
    if found is None:
        raise _Damage(f"フォルダがありません: {path.name}")
    if not stat.S_ISDIR(found.st_mode):
        raise _Damage(f"フォルダがリンクか別の種類です: {path.name}")


def _check_folders(content_dir: Path, rel: str) -> None:
    """枠のフォルダと、キャッシュの置き場から枠までの途中のフォルダに、リンクが無いことを確かめる。"""
    depth = len(_parts(rel)) - 1
    for folder in (content_dir, *list(content_dir.parents)[:depth]):
        _check_folder(folder)


def _file_size(content_dir: Path, name: str, seen: set[Path]) -> int:
    """枠の中の通常のファイルの大きさ。`seen` は確かめ済みの途中のフォルダ。"""
    *folders, last = _parts(name)
    path = content_dir
    for folder in folders:
        path = path / folder
        if path not in seen:
            _check_folder(path)
            seen.add(path)
    found = _lstat(path / last)
    if found is None:
        raise _Damage(f"ファイルがありません: {name}")
    if not stat.S_ISREG(found.st_mode):
        raise _Damage(f"ファイルがリンクか別の種類です: {name}")
    return found.st_size


def _sidecar(rel: str, suffix: str) -> str:
    return f"{base._LAYER_FOR_SIDECAR_SUFFIX[suffix]}/{rel}{suffix}"


def _check_recorded(meta: dict, content_dir: Path, rel: str, suffixes: tuple[str, ...]) -> None:
    files, sizes = meta.get("files"), meta["sizes"]
    if (not isinstance(sizes, dict) or not isinstance(files, list) or len(files) != len(sizes)
            or not all(isinstance(name, str) and name in sizes for name in files)):
        raise _Damage("大きさの記録が壊れています")
    seen: set[Path] = set()
    for name, size in sizes.items():
        actual = _file_size(content_dir, name, seen)
        if actual != size:
            raise _Damage(f"大きさが保存時と違います: {name}（保存時 {size}・今 {actual}）")
    for suffix in suffixes:      # 復元は記録ではなく置いてあるファイルを拾うため、後から混ざったものも拒む
        name = _sidecar(rel, suffix)
        if name not in sizes and _lstat(content_dir / name) is not None:
            raise _Damage(f"保存時に無かったファイルがあります: {name}")


def _unrecorded_names(meta: dict, content_dir: Path, rel: str, suffixes: tuple[str, ...]) -> list[str]:
    """旧い枠にあるはずのファイル（一覧・今あるもの・集計から必ず作られたと分かるもの）。"""
    files, counts = meta.get("files"), meta.get("rep_delta") or {}
    if isinstance(files, list):
        if not all(isinstance(name, str) for name in files):
            raise _Damage("ファイルの一覧が壊れています")
        names = list(files)
    else:
        assets = content_dir / "rag" / (rel + ".assets")
        names = [path.relative_to(content_dir).as_posix() for path in sorted(assets.rglob("*"))
                 if path.is_symlink() or not path.is_dir()] if assets.is_dir() else []
        if counts.get("human_md_sig"):   # 一覧がある枠は一覧を正とする（版の記録だけあって `.md` を書かない資料がある）
            names.append(_sidecar(rel, ".md"))
    names += [_sidecar(rel, suffix) for suffix in suffixes
              if _lstat(content_dir / _sidecar(rel, suffix)) is not None]
    if counts.get("evidence_ir_generated"):
        names.append(_sidecar(rel, ".evidence.json"))
    if counts.get("rag_generated"):
        names += [_sidecar(rel, ".rag.md"), _sidecar(rel, ".rag_chunks.jsonl")]
    return list(dict.fromkeys(names))


def _check_unrecorded(meta: dict, content_dir: Path, rel: str, suffixes: tuple[str, ...]) -> None:
    seen: set[Path] = set()
    sizes = {name: _file_size(content_dir, name, seen)
             for name in _unrecorded_names(meta, content_dir, rel, suffixes)}
    for suffix in _NEVER_EMPTY_SUFFIXES:
        if sizes.get(_sidecar(rel, suffix)) == 0:
            raise _Damage(f"中身が空です: {_sidecar(rel, suffix)}")
    chunks, rag_md = _sidecar(rel, ".rag_chunks.jsonl"), _sidecar(rel, ".rag.md")
    if chunks in sizes:
        _check_chunk_rows(content_dir / chunks, content_dir / rag_md if rag_md in sizes else None)


def _check_chunk_rows(chunks: Path, rag_md: Path | None) -> None:
    """断片が最後まで読め、件数が rag.md の目印と同じことを確かめる（件数の一致は索引へ入れるときの条件と同じ）。"""
    rows, last = 0, ""
    try:
        with json_io.open_text_maybe_gzip(chunks) as stream:
            for line in stream:
                if line.strip():
                    rows, last = rows + 1, line
        if last:
            json.loads(last)
        if rag_md is None:
            return
        with json_io.open_text_maybe_gzip(rag_md) as stream:
            anchors = sum(1 for line in stream if _CHUNK_ANCHOR_RE.match(line))
    except (OSError, ValueError, *json_io.GZIP_READ_ERRORS) as exc:
        raise _Damage(f"断片を最後まで読めません: {chunks.name}（{exc.__class__.__name__}）") from exc
    if rows != anchors:
        raise _Damage(f"断片の件数が rag.md と違います: {chunks.name}（断片 {rows}・rag.md {anchors}）")
