"""書込・削除が途中で失敗しても、それまでのキャッシュを失わない。"""
import sqlite3
from array import array
from contextlib import closing

import pytest

from sherpa.es import embed_cache as cache

WORLD, DIM = "retention_test", 1024


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(cache.worlds, "semantic_dir", lambda world: tmp_path)


def seed_db(keys, trigger):
    """既存の行と残す一覧を入れてから、失敗を起こすトリガーを付ける。"""
    with closing(cache._embed_cache_connect(WORLD, create=True)) as conn, conn:
        conn.executemany("INSERT INTO kv3(key, vec) VALUES (?, ?)",
                         [(key, i.to_bytes(2, "big") * (DIM // 2)) for i, key in enumerate(keys)])
        conn.execute(cache._KEPT_DDL)
        conn.execute("INSERT INTO kept(key) VALUES (?)", (keys[0],))
        conn.execute(trigger)


def snapshot():
    """保存値と残す一覧を、製品の接続を通さずに読む。"""
    with closing(sqlite3.connect(cache._embed_cache_i8_path(WORLD))) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return (conn.execute("SELECT rowid, key, vec FROM kv3 ORDER BY key").fetchall(),
                conn.execute("SELECT key FROM kept ORDER BY key").fetchall())


def test_constraint_error_propagates_and_keeps_previous_data():
    """制約違反は破損ではないので、DB を作り直さずに OSError を伝え、同じバッチの更新と追加も戻す。"""
    keys = [f"old-{i}" for i in range(3)]
    seed_db(keys, "CREATE TRIGGER reject_write BEFORE INSERT ON kv3 WHEN NEW.key = 'rejected' "
                  "BEGIN SELECT RAISE(ABORT, 'write rejected'); END")
    before = snapshot()
    assert len(before[0]) == len(keys)

    # 拒否される鍵を最後に置き、既存行の更新と新規行の追加が済んだ後で失敗させる
    vector = array("f", [0.5, -0.5] * (DIM // 2))
    batch = {key: vector for key in (keys[0], "new", "rejected")}
    with pytest.raises(OSError, match="write rejected") as caught:
        cache._embed_cache_write_batch(WORLD, batch)

    assert isinstance(caught.value.__cause__, sqlite3.IntegrityError), "想定外の理由で失敗しました"
    assert snapshot() == before, "失敗した書込の前のデータが保持されていません"


def test_failed_last_delete_rolls_back_all_chunks_and_reports_zero():
    """2 チャンク目の失敗で 1 チャンク目の削除も戻り、戻した分を削除件数に含めない。"""
    keys = [f"key-{i:04d}" for i in range(501)]
    assert [len(chunk) for chunk in cache._sql_chunks(keys)] == [500, 1]
    # 残り 1 行のときだけ拒否し、1 チャンク目の 500 件が消えた後の失敗であることを保証する
    seed_db(keys, "CREATE TRIGGER reject_delete BEFORE DELETE ON kv3 "
                  "WHEN (SELECT count(*) FROM kv3) = 1 "
                  "BEGIN SELECT RAISE(ABORT, 'delete rejected'); END")
    before = snapshot()
    assert len(before[0]) == len(keys)

    deleted = cache._embed_cache_delete_keys(WORLD, keys)

    assert snapshot() == before, "失敗した削除が全て戻っていません"
    assert deleted == 0, "ロールバックした削除が件数に含まれています"
