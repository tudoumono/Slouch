"""保存済みの埋め込みを、キャッシュに書き込まずに本文と照合して数える。"""
from __future__ import annotations

import hashlib
import sqlite3
import stat
from contextlib import contextmanager

from .. import embeddings
from ..publication import binding
from . import base, embed_cache

_BATCH = 500
# 索引を作る間、既存の行の鍵は `live` か `kept_next` にも書かれる。約 110 B の鍵に、B-tree の空きと WAL に重ねて書く分を見込む。
KEY_COPY_BYTES = 512


def _identity(world: str) -> tuple[str | None, str | None]:
    """鍵の材料になる提供元とモデル。接続先には問い合わせない。"""
    record = binding.current(world)
    if record is None:
        ec = embeddings.cfg(probe=False) or {}
        return ec.get("provider"), ec.get("model")
    saved = record["settings"]
    provider = saved.get("provider")
    # 公開設定は接続先の種類で区別するが、鍵は送信時の提供元名で作る（`publication.models.configured`）
    return ("openai" if provider in {"azure", "custom"} else provider), saved.get("model")


class SavedVectors:
    """読み取り専用で開いた埋め込みキャッシュ。"""

    def __init__(self, conn, provider: str, model: str):
        self._conn, self._provider, self._model = conn, provider, model
        self.kind = conn.kind
        self.rows = int(conn.execute(f"SELECT count(*) FROM {conn.table}").fetchone()[0])

    def count(self, texts: list, dim: int) -> int:
        """`texts`（重複なし）のうち、次元 `dim` で再利用できる件数。壊れた値は数えない。"""
        ec = {"provider": self._provider, "model": self._model, "dim": dim}
        found: dict = {}
        embed_cache._read_vectors(self._conn, [embed_cache._chunk_key(ec, text) for text in texts], dim, found)
        return len(found)

    def close(self) -> None:
        self._conn.close()


def open_saved(world: str) -> SavedVectors | None:
    """保存が無ければ None。あるのに照合できなければ OSError（0 件とは区別する）。"""
    path = embed_cache._embed_cache_db_path(world)
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(info.st_mode):
        raise OSError("埋め込みキャッシュが通常のファイルではありません")
    if not info.st_size:
        return None
    try:
        provider, model = _identity(world)
    except Exception as exc:
        raise OSError("埋め込みの設定を確認できません") from exc
    if not provider or not model:
        raise OSError("埋め込みの設定が決まっていません")
    kind = embed_cache._embed_cache_kind(path)
    conn = None
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1, factory=embed_cache._EmbedConn)
        conn.kind, conn.table = kind, embed_cache._EMBED_CACHE_TABLES[kind]
        return SavedVectors(conn, provider, model)
    except sqlite3.Error as exc:
        if conn is not None:
            conn.close()
        raise OSError("埋め込みキャッシュを読めません") from exc


class InputCounter:
    """埋め込む文を、同じ文は 1 件として数え、次元ごとに保存済みの件数を照合する。
    守ること: 数えられなくなったら、途中までの件数を結果として返さない。"""

    def __init__(self, saved: SavedVectors | None, dims, *, unreadable: bool = False):
        self.saved = saved
        self._unreadable = unreadable
        self._hits = {dim: 0 for dim in dims if dim > 0}
        self._inputs = 0
        self._texts: list = []
        self._broken = False
        # 名前の無い一時 DB。資料の数に比例するメモリを使わず、閉じると消える。
        self._seen = sqlite3.connect("")
        self._seen.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")

    def add(self, text: str) -> None:
        if self._broken:
            return
        digest = hashlib.sha1(text.encode("utf-8")).digest()
        try:
            new = self._seen.execute("INSERT OR IGNORE INTO seen(digest) VALUES (?)", (digest,)).rowcount
        except sqlite3.Error as exc:
            base._embed_log.warning("es_index: 埋め込む文を数えられません: %s", type(exc).__name__)
            self._broken = True
            self._texts = []
            return
        if not new:
            return
        self._inputs += 1
        if self.saved is not None:
            self._texts.append(text)
            if len(self._texts) >= _BATCH:
                self._flush()

    def _flush(self) -> None:
        texts, self._texts = self._texts, []
        if not texts or self.saved is None:
            return
        try:
            for dim in self._hits:
                self._hits[dim] += self.saved.count(texts, dim)
        except sqlite3.Error as exc:
            base._embed_log.warning("es_index: 保存済みの埋め込みを照合できません: %s", type(exc).__name__)
            self.saved, self._unreadable = None, True

    def inputs(self) -> int | None:
        return None if self._broken else self._inputs

    def hits(self, dim: int) -> int | None:
        """保存済みの件数。照合できなければ None、保存が無ければ 0。"""
        self._flush()
        return None if self._broken or self._unreadable else self._hits.get(dim)

    def close(self) -> None:
        self._seen.close()


@contextmanager
def counting(world: str, dim: int):
    """保存済みの埋め込みを照合できるときだけ `InputCounter` を渡す。無い・読めないときは None（全部をこれから作る量で見る）。"""
    saved = None
    if dim:
        try:
            saved = open_saved(world)
        except OSError as exc:
            base._embed_log.warning("es_index: 保存済みの埋め込みを照合できないため、全件分の容量で確認します: world=%s・%s", world, exc)
    if saved is None:
        yield None
        return
    try:
        counter = InputCounter(saved, [dim])
        try:
            yield counter
        finally:
            counter.close()
    finally:
        saved.close()
