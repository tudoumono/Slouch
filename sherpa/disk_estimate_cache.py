"""埋め込みキャッシュ（SQLite）の 1 行が占める大きさの見積もり。

形式（i8・f32）とページの大きさから、端数や索引の分も含めた 1 行ぶんのバイト数を出す。
設計: docs/design/operations.md「取り込み前のディスク容量の見積もり」
"""
from __future__ import annotations

import math
import stat

from .es import embed_cache

# 1 次元 1B ＋ 1 行ぶんの固定分。
_EMBED_CACHE_BYTES_PER_DIM = 1
_EMBED_CACHE_ROW_BYTES = 700
_F32_PAGE_BYTES = 65536  # 旧形式（f32）の DB を作るときのページの大きさ（`embed_cache._embed_cache_connect`）


def _cache_row_bytes(dim: int, page: int = 4096) -> int:
    """i8 の指定ページで、次の行が入らず余る領域も含める。"""
    payload = dim * _EMBED_CACHE_BYTES_PER_DIM
    # 鍵と行ヘッダーに 100 B、別の主キー索引と内部ページに 160 B を見込む。
    rows = max(1, (page - 8) // (payload + 100))
    allocated = math.ceil(page / rows) + 160
    if payload + 100 > page - 35:
        # 大きい行は専用ページに加え、葉ページにも一部が残る。
        allocated += page // 8
    return max(payload + _EMBED_CACHE_ROW_BYTES, allocated)


def _uses_large_cache_pages(world: str) -> bool:
    try:
        path = embed_cache._embed_cache_db_path(world)
        if embed_cache._embed_cache_kind(path) != "i8":
            return False
        try:
            info = path.lstat()
        except FileNotFoundError:
            return True
        if not stat.S_ISREG(info.st_mode):
            return False
        if info.st_size == 0:
            return True
        # 再開時に既存の 32 KiB DB を 4 KiB と見積もると、空きがあっても停止し得る。
        with path.open("rb") as stream:
            return stream.read(18) == b"SQLite format 3\0" + embed_cache.I8_PAGE_SIZE.to_bytes(2, "big")
    except OSError:
        return False


def _f32_row_bytes(dim: int) -> int:
    """旧形式（f32）の 1 行。高次元では 1 ページに数行しか入らないため、ページの端数も含める。"""
    payload = dim * 4
    # 鍵は接続先の印を含めて約 110 B。行の管理情報と合わせて 128 B、主キー索引に 256 B を見込む。
    rows = max(1, (_F32_PAGE_BYTES - 8) // (payload + 128))
    return max(payload + _EMBED_CACHE_ROW_BYTES, math.ceil(_F32_PAGE_BYTES / rows) + 256)
