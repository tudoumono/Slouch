"""順不同で再投入しても同じ行で値が更新され、満杯時はバッチ全体が戻る。"""
import json
import random
import socket
import sqlite3
from array import array
from contextlib import closing

import pytest

from sherpa.es import embed_cache as cache

WORLD, DIM = "upsert_test", 1024
ROWS, BATCH, EXTRA = 40, 10, 40
KINDS = [("i8", 32768), ("f32", 65536), ("json", 4096)]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("試験中の外部通信は禁止です")
    for owner, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"),
                        (socket.socket, "sendto"), (socket, "getaddrinfo")):
        monkeypatch.setattr(owner, name, refuse)
    monkeypatch.setattr(cache.worlds, "semantic_dir", lambda world: tmp_path)


def make_vectors(prefix, count, seed):
    rng = random.Random(seed)
    return {f"{prefix}-{i:04d}": array("f", (rng.uniform(-1, 1) for _ in range(DIM))) for i in range(count)}


def encode(kind, vector):
    if kind == "i8":
        return array("b", cache.embeddings.quantize_vector(vector)).tobytes()
    if kind == "f32":
        return bytes(cache.embeddings.vector_to_bytes(vector))
    return json.dumps(cache.embeddings.vector_to_json(vector))


def encode_all(kind, vectors):
    return {key: encode(kind, vector) for key, vector in vectors.items()}


def write_in_batches(vectors, keys):
    for start in range(0, len(keys), BATCH):
        batch = keys[start:start + BATCH]
        cache._embed_cache_write_batch(WORLD, {key: vectors[key] for key in batch})
        yield batch


def seed_db(kind, page_size, vectors):
    """旧形式は製品側で新規作成されないため、空の表だけ直接作り、行は製品の関数で入れる。"""
    path = {"i8": cache._embed_cache_i8_path, "f32": cache._embed_cache_f32_path,
            "json": cache._embed_cache_legacy_path}[kind](WORLD)
    table = cache._EMBED_CACHE_TABLES[kind]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"PRAGMA page_size={page_size}")
        conn.execute(f"CREATE TABLE {table} (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    for _ in write_in_batches(vectors, list(vectors)):
        pass
    assert cache._embed_cache_db_path(WORLD) == path, "別の形式の DB に切り替わっています"
    return path, table


def snapshot(path, table):
    """保存値・rowid・使用ページ数を、製品の接続を通さずに読む。"""
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = conn.execute(f"SELECT rowid, key, vec FROM {table}").fetchall()
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
    values = {key: vec for _, key, vec in rows}
    assert len(values) == len(rows), "キーが重複しています"
    return values, {key: rowid for rowid, key, _ in rows}, pages


@pytest.mark.parametrize(("kind", "page_size"), KINDS, ids=[kind for kind, _ in KINDS])
def test_shuffled_rewrite_swaps_values_in_place(kind, page_size):
    """新旧の値を順不同で 3 回入れ替えても、件数・rowid・ページ数が変わらない。"""
    old = make_vectors("key", ROWS, seed=1)
    # 逆順にすると値は変わるが保存長は変わらず、ページ数の増加を書き込み方法だけに帰せる
    new = {key: vector[::-1] for key, vector in old.items()}
    old_encoded, new_encoded = encode_all(kind, old), encode_all(kind, new)
    assert all(old_encoded[key] != new_encoded[key] for key in old), "新旧の値に差がありません"
    assert all(len(old_encoded[key]) == len(new_encoded[key]) for key in old), "新旧の保存長が違います"

    path, table = seed_db(kind, page_size, old)
    values, rowids, pages = snapshot(path, table)
    assert values == old_encoded, "初回の保存値が一致しません"

    expected = dict(old_encoded)
    rng = random.Random(2)
    for vectors, encoded in ((new, new_encoded), (old, old_encoded), (new, new_encoded)):
        keys = list(old)
        rng.shuffle(keys)
        for batch in write_in_batches(vectors, keys):
            expected.update((key, encoded[key]) for key in batch)
            now_values, now_rowids, now_pages = snapshot(path, table)
            assert len(now_values) == ROWS, "件数が変わりました"
            assert now_values == expected, "対象の行だけが新しい値になっていません"
            assert now_rowids == rowids, "行が更新ではなく削除・追加されています"
            if kind != "json":
                assert now_pages <= pages, f"DB が肥大化しました（{pages} -> {now_pages} ページ）"
    assert expected == new_encoded


@pytest.mark.parametrize(("kind", "page_size"), KINDS, ids=[kind for kind, _ in KINDS])
def test_disk_full_rolls_back_whole_batch(monkeypatch, kind, page_size):
    """更新の後の追加で容量が尽きたら、済んでいた更新も含めて全て元に戻り、再試行で成功する。"""
    old = make_vectors("key", ROWS, seed=3)
    changed = random.Random(4).sample(list(old), BATCH)
    batch = {key: old[key][::-1] for key in changed}
    batch.update(make_vectors("extra", EXTRA, seed=5))
    path, table = seed_db(kind, page_size, old)
    before = snapshot(path, table)

    connect, statements = cache._embed_cache_connect, []

    def connect_without_room(world, *, create):
        conn = connect(world, create=create)
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}").fetchone()
        conn.set_trace_callback(lambda sql: statements.append(sql.lstrip()[:6].upper()))
        return conn

    # 既存行の更新が済んだ後の追加で失敗させるため、ページ数の上限で容量不足（OperationalError）を起こす
    with monkeypatch.context() as patch:
        patch.setattr(cache, "_embed_cache_connect", connect_without_room)
        with pytest.raises(OSError) as caught:
            cache._embed_cache_write_batch(WORLD, batch)
    assert isinstance(caught.value.__cause__, sqlite3.OperationalError), "想定外の理由で失敗しました"
    assert statements.count("INSERT") > len(changed), "既存行の更新が済む前に失敗しました"

    values, rowids, pages = snapshot(path, table)
    assert values == before[0], "失敗したバッチの一部が残っています"
    assert rowids == before[1], "失敗後に行が入れ替わっています"
    assert pages == before[2], "失敗後に DB が肥大化しました"

    cache._embed_cache_write_batch(WORLD, batch)
    values, rowids, _ = snapshot(path, table)
    assert len(values) == ROWS + EXTRA, "再試行後の件数が違います"
    assert values == {**before[0], **encode_all(kind, batch)}, "再試行後の保存値が一致しません"
    assert {key: rowids[key] for key in old} == before[1], "再試行で既存の行が削除・追加されています"
