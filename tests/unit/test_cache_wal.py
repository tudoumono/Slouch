"""limit_wal_growth の合成テスト(実物の SQLite を tmp_path 上でのみ使用)。"""
import sqlite3
from contextlib import closing

import pytest

from sherpa.es.cache_wal import limit_wal_growth


def _pragma(conn, name):
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


@pytest.mark.parametrize(
    ("page_size", "before", "expected"),
    [(4096, 1000, 1000), (4096, 5000, 5000), (32768, 1000, 125), (65536, 1000, 62), (32768, 50, 50), (32768, 0, 0)],
)
def test_checkpoint_tracks_page_size(tmp_path, page_size, before, expected):
    """4KiB 超のページだけ 4KiB×1000 相当へ切り捨てで制限し、既に小さい値と明示的な 0 は維持する。"""
    with closing(sqlite3.connect(tmp_path / "cache.db")) as conn:
        conn.execute(f"PRAGMA page_size={page_size}")
        assert _pragma(conn, "journal_mode=WAL") == "wal"
        conn.execute(f"PRAGMA wal_autocheckpoint={before}")
        limit_wal_growth(conn)
        assert _pragma(conn, "page_size") == page_size
        assert _pragma(conn, "wal_autocheckpoint") == expected


def test_other_connections_and_data_are_unchanged(tmp_path):
    """設定は渡した接続だけに効き、別接続の設定も保存済みの行も変わらない。"""
    path = tmp_path / "cache.db"
    with closing(sqlite3.connect(path)) as conn, closing(sqlite3.connect(path)) as other:
        conn.execute("PRAGMA page_size=32768")
        assert _pragma(conn, "journal_mode=WAL") == "wal"
        with conn:
            conn.execute("CREATE TABLE t (v TEXT)")
            conn.execute("INSERT INTO t VALUES ('既存')")
        other.execute("PRAGMA wal_autocheckpoint=777")
        version = _pragma(other, "data_version")
        limit_wal_growth(conn)
        assert [_pragma(c, "wal_autocheckpoint") for c in (conn, other)] == [125, 777]
        assert _pragma(other, "data_version") == version
        assert other.execute("SELECT v FROM t").fetchall() == [("既存",)]
