"""止まった初回の取り込みが残した変換結果と埋め込みを、書き換えずに照合する。
使い回せると確かめた分だけを追加容量から除き、確かめられない資料は、最初から作る量のまま残す。
"""
from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .. import corpus_docs, disk_estimate, json_io, worlds
from ..es import doc_chunks, embed_cache, initial_volume, rag_chunks, saved_vectors
from ..publication import binding
from . import background
from .derived import conv_cache

_log = logging.getLogger("sherpa.ingest.convert")

_BLOCK = 4096
_READ_ERRORS = (OSError, ValueError, KeyError, EOFError, TypeError,
                *json_io.GZIP_READ_ERRORS, rag_chunks.RagChunkLineTooLarge)
_EMBEDDED = frozenset({name for name, coef in disk_estimate.COEFS.items() if coef.embedded} | {"archive"})


@dataclass
class _Plan:
    """表をまとめる行数 1 通りぶんの集計。"""
    counter: saved_vectors.InputCounter
    volume: initial_volume.Volume = field(default_factory=initial_volume.Volume)
    partial: int = 0


class SavedWork:
    """`find` で変換結果を、`measure` で埋め込む文を照合し、`remaining` で追加容量を出す。"""

    def __init__(self, world: str, root: Path, sig: str | None, vectors, rows, dims, *, unreadable: bool):
        self.world, self.vectors, self.unreadable = world, vectors, unreadable
        self.content: dict[str, Path] = {}
        self.unmeasured = 0   # 埋め込みの対象になりうるのに、文を数えられなかった資料
        self.read_failed = False   # 読み直せば結果が変わりうる失敗があったか
        self.plans = {n: _Plan(saved_vectors.InputCounter(vectors, dims, unreadable=unreadable)) for n in rows}
        self._root, self._sig = root, sig
        self._rag_exts = rag_chunks._rag_chunk_source_exts()
        self._copies: int | None = None

    def close(self) -> None:
        for plan in self.plans.values():
            plan.counter.close()
        if self.vectors is not None:
            self.vectors.close()

    def source_exts(self) -> frozenset:
        """`find` が原本の属性を見る拡張子。"""
        return frozenset() if self._sig is None else self._rag_exts

    def find(self, rel: str, path: Path) -> bool:
        """今の原本と変換の版で使い回せる変換結果があるか。実際の復元と同じ条件で見る。"""
        if self._sig is None or path.suffix.lower() not in self._rag_exts:
            return False
        try:
            key = conv_cache._conv_cache_source_key(path, self._sig)
            hit = conv_cache._conv_cache_lookup(self._root, rel, key) if key else None
        except _READ_ERRORS:
            self.read_failed = True
            return False
        if hit is None:
            return False
        self.content[rel] = hit[1]
        return True

    def measure(self, sources, source_root) -> None:
        """`sources`（`(rel, 原本の Path, 明細の値)`）の埋め込む文を数える。変換結果の照合（`find`）の後に呼ぶ。"""
        source_ext, text_ext = disk_estimate._family_sets()
        for rel, path, identity in sources:
            background.raise_if_stop_requested()
            family = disk_estimate.family_of(rel, source_ext, text_ext)
            if family in _EMBEDDED and not self._measure_one(rel, path, identity, family, source_root):
                self.unmeasured += 1

    def _measure_one(self, rel, path, identity, family, source_root) -> bool:
        content = self.content.get(rel)
        if content is not None:
            derived = content / "rag"
            if rag_chunks._safe_rag_chunks_path(derived, rel)[0] is None:
                return False
            doc = {"name": rel, "state": "ok", "md_path": str(content / "md" / (rel + ".md"))}
            return all([self._read(doc, derived, family, identity, n, [plan]) for n, plan in self.plans.items()])
        if family != "document":
            return False
        try:
            st = path.stat()
            if list(identity) != [st.st_mtime_ns, st.st_ctime_ns, st.st_size]:
                return False
            docs = list(corpus_docs._iter_world_documents(
                self.world, include_rag=True, root=source_root, files=[(path, rel)]))
        except _READ_ERRORS:
            self.read_failed = True
            return False
        # 文書テキストの切り方は表の行数によらないので、1 回だけ読んで全部の集計に足す。
        return all([self._read(doc, None, family, identity, next(iter(self.plans)), list(self.plans.values()))
                    for doc in docs])

    def _records(self, doc, derived, rows):
        record = binding.current(self.world) or {}
        settings = {**(record.get("settings") or {}), "embed_table_max_rows": rows}
        # 行数は断片の列を作るときに決まる。鍵は公開先の設定で作るので、読む間は選び替えない。
        with binding.select(self.world, {**record, "settings": settings}):
            return doc_chunks._iter_doc_chunk_records(self.world, doc, derived, self._rag_exts)

    def _read(self, doc, derived, family, identity, rows, plans) -> bool:
        stats = [0, 0]

        def add(text):
            for plan in plans:
                plan.counter.add(text)

        try:
            records, degraded = self._records(doc, derived, rows)
            if degraded is not None:   # 壊れた変換結果の粗い切り方は、量の根拠にしない
                empty = degraded.get("reason") == "empty_text"
                self.read_failed |= not empty
                return empty
            if records is None:
                return False
            initial_volume.count_records(records, family, stats, add)
        except _READ_ERRORS as exc:
            self.read_failed = True
            _log.warning("保存済みの変換結果か文書テキストを読めないため、原本の見積もりを使います: %s", type(exc).__name__)
            for plan in plans:
                plan.partial += stats[1]
            return False
        for plan in plans:
            plan.volume.add(doc["name"], identity, family, stats)
        return True

    def _restore_bytes(self, linked: bool) -> int:
        """変換結果を戻すときに増える量。リンクできれば来歴とディレクトリだけ、できなければ中身の写しも要る。"""
        total = sum(disk_estimate._DERIVED_FILE_BYTES + disk_estimate._DERIVED_ALL_FILE_BYTES
                    + _BLOCK * (4 + 3 * rel.count("/")) for rel in self.content)
        if linked:
            return total
        if self._copies is None:
            self._copies = sum(map(_tree_bytes, self.content.values()))
        return total + self._copies

    def remaining(self, needs: dict, pending: dict, dim: int, rows: int, *, linked: bool, measured=None) -> dict:
        """全件ぶんの `needs` から保存済みの分を除く。`pending` は、変換結果の無い資料だけで出した必要量。"""
        plan = self.plans[rows]
        out = {**needs, "derived": pending["derived"] + self._restore_bytes(linked), "tmp": pending["tmp"]}
        out = initial_volume.raise_to_measured(out, plan.volume, dim, measured=measured, max_rows=rows)
        return initial_volume.without_saved(self.world, out, dim, plan.counter, plan.partial)

    def reduced(self, needs: dict, pending: dict, sources, source_root, dim: int, rows: int, *,
                linked: bool, measured=None) -> dict:
        """取り込みの直前の判定用に、数えてから `remaining` を返す。照合に失敗したら全件ぶんの `needs` のまま判定させる。"""
        try:
            self.measure(sources, source_root)
            return self.remaining(needs, pending, dim, rows, linked=linked, measured=measured)
        except background.StopRequested:
            raise
        except Exception:
            self.read_failed = True
            _log.warning("保存済みの分を確かめられないため、全件分の容量で確認します: world=%s", self.world, exc_info=True)
            return needs


def _file_state(path: Path) -> tuple | None:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size


def _slot_state(cache_root: Path, rel: str) -> tuple | None:
    """変換結果の枠の鍵と中身の状態。鍵が無ければ None（中身だけでは使い回せない）。中身は stat だけで見る。"""
    meta_path, content = conv_cache._conv_cache_slot(cache_root, rel)
    key = _file_state(meta_path)
    if key is None:
        return None
    top = _file_state(content)
    if top is None:
        return key, None, ()

    def fail(exc):
        raise exc

    paths = sorted(os.path.join(folder, name)
                   for folder, _dirs, names in os.walk(content, onerror=fail) for name in names)
    return key, top, tuple((path, _file_state(Path(path))) for path in paths)


def _vectors_state(world: str) -> tuple:
    path = embed_cache._embed_cache_db_path(world)
    wal = _file_state(path.with_name(path.name + "-wal"))
    # 読み取りで開いただけでも空の WAL ができるため、空と無しを区別しない。
    return saved_vectors._identity(world), str(path), _file_state(path), wal if wal and wal[-1] else None


def state_digest(world: str, dim: int, conditions, sources) -> str | None:
    """容量の判定に使う条件・資料（`(rel, 明細の値)`）・保存済みの結果が同じかを比べる値。確かめられなければ None。

    守ること: 資料は 1 件ずつ読み、溜めない。原本には触れない。
    """
    digest = hashlib.sha256()

    def add(*values):
        digest.update(repr(values).encode("utf-8") + b"\n")

    try:
        root = conv_cache._conv_cache_root_for(worlds.derived_dir(world) / "md")
        add(dim, conditions, conv_cache._current_conv_cache_pipeline_sig(), _vectors_state(world) if dim else None)
        for rel, identity in sources:
            add(rel, list(identity), _slot_state(root, rel))
    except background.StopRequested:
        raise
    except Exception as exc:
        _log.warning("前の確認と同じ状態か確かめられないため、数え直します: world=%s・%s", world, type(exc).__name__)
        return None
    return digest.hexdigest()


def _tree_bytes(root: Path) -> int:
    def fail(exc):
        raise exc

    return sum((os.lstat(os.path.join(folder, name)).st_size + _BLOCK - 1) // _BLOCK * _BLOCK
               for folder, _dirs, names in os.walk(root, onerror=fail) for name in names)


def _open(world: str, rows, dims, always: bool) -> SavedWork | None:
    root = conv_cache._conv_cache_root_for(worlds.derived_dir(world) / "md")
    sig = conv_cache._current_conv_cache_pipeline_sig() if root.is_dir() and not root.is_symlink() else None
    vectors, unreadable = None, False
    if any(dims):
        try:
            vectors = saved_vectors.open_saved(world)
        except OSError as exc:
            unreadable = True
            _log.warning("保存済みの埋め込みを照合できません: world=%s・%s", world, exc)
    if sig is None and vectors is None and not always:
        return None
    return SavedWork(world, root, sig, vectors, rows, dims, unreadable=unreadable)


@contextmanager
def opened(world: str, rows, dims, *, always: bool = False):
    """前の回の結果の照合を始める。残っていない・照合を始められないときは None（最初から作る量で見る）。
    `always` なら結果が無くても渡し、始められない理由は例外で返す。"""
    try:
        work = _open(world, rows, dims, always)
    except Exception:
        if always:
            raise
        _log.warning("前の回の変換結果を照合できないため、全件分の容量で確認します: world=%s", world, exc_info=True)
        work = None
    try:
        yield work
    finally:
        if work is not None:
            work.close()
