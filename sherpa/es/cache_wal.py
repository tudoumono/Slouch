"""SQLite接続のWAL肥大化を抑えるヘルパー。"""

import sqlite3
from contextlib import closing

_BASE_PAGE_SIZE = 4096
_TARGET_WAL_BYTES = _BASE_PAGE_SIZE * 1000


def limit_wal_growth(conn: sqlite3.Connection) -> None:
    """WAL済み接続の自動チェックポイント閾値を約4MB(4KiB×1000)相当まで下げる。

    閾値はページ数指定のため、ページが大きいDBでは既定値のままだとWALもその分大きくなる。
    変更はこの接続の設定だけで、DBファイルや他の接続には影響しない。
    WALサイズの上限は保証しない。長期readerがいる間はチェックポイントが完了できず、
    WALを先頭から再利用できないため、閾値を超えて増え続けうる。
    """
    with closing(conn.cursor()) as cur:
        cur.row_factory = None  # 呼び出し元のrow_factoryに依存せず、列を位置で読むため
        page_size = cur.execute("PRAGMA main.page_size").fetchone()[0]
        if page_size <= _BASE_PAGE_SIZE:
            return
        target = _TARGET_WAL_BYTES // page_size
        current = cur.execute("PRAGMA wal_autocheckpoint").fetchone()[0]
        # 0(自動実行の無効化)や、より小さい閾値は呼び出し元の意図として尊重する
        if current > target:
            cur.execute(f"PRAGMA wal_autocheckpoint={target}").fetchone()
