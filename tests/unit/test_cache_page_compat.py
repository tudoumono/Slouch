"""埋め込みキャッシュの page_size と容量見積もりの一致を、合成ベクトルと一時ディレクトリだけで確かめる。"""
import random
import socket
import sqlite3
from array import array
from contextlib import closing

import pytest

from sherpa import disk_estimate, es_publish
from sherpa.es import embed_cache as cache

WORLD, DIM, ES_BYTES = "page_size_test", 3072, 50_000_000
ROWS, SEEDED, BATCH = 510, 200, 150  # ROWS は読み取りの IN 節の上限（500）をまたぐ件数
# 1 行の見積もり。製品の計算式と独立に固定する
NEW_ROW_BYTES = 3772  # i8・32 KiB ページ
OLD_ROW_BYTES = 4256  # i8・4 KiB ページ: 1 ページに 1 行（4,096）＋索引 160
F32_ROW_BYTES = 13364  # f32: 64 KiB に 12,416 B（ベクトル 12,288＋鍵など 128）が 5 行で 13,108 ＋索引 256


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("試験中の外部通信は禁止です")
    for owner, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "getaddrinfo")):
        monkeypatch.setattr(owner, name, refuse)
    monkeypatch.setattr(cache.worlds, "semantic_dir", lambda world: tmp_path)
    base = {"es": ES_BYTES, "embed": ROWS * disk_estimate._cache_row_bytes(DIM)}
    monkeypatch.setattr(disk_estimate, "manifest_needs", lambda manifest, dim, **kwargs: dict(base))


def blob(kind, vector):
    if kind == "f32":
        return bytes(cache.embeddings.vector_to_bytes(vector))
    return array("b", cache.embeddings.quantize_vector(vector)).tobytes()


def assert_estimates(row_bytes):
    """事前見積もりと再構築時の見積もりが一致し、書き込む DB の形式とページに合う 1 行の大きさになる。"""
    advance = disk_estimate.registration_cache_needs(disk_estimate.manifest_needs({}, DIM), WORLD, DIM)
    rebuild = es_publish.RebuildEstimate(world=WORLD, manifest={})
    assert rebuild.required({"dim": DIM}) == es_publish.space_need(0, advance["es"]), "ES の必要量が一致しません"
    assert rebuild.cache == advance["embed"], "キャッシュの必要量が一致しません"
    assert advance == {"es": ES_BYTES, "embed": ROWS * row_bytes}, "1 行の大きさの補正が想定と違います"


@pytest.mark.parametrize(("kind", "table", "existing", "expected", "row_bytes"), [
    ("i8", "kv3", None, 32768, NEW_ROW_BYTES), ("i8", "kv3", 4096, 4096, OLD_ROW_BYTES),
    ("f32", "kv2", 4096, 4096, F32_ROW_BYTES), ("f32", "kv2", 65536, 65536, F32_ROW_BYTES),
], ids=["new-i8", "existing-i8", "existing-f32-4k", "existing-f32-64k"])
def test_page_size_vectors_and_estimates(tmp_path, kind, table, existing, expected, row_bytes):
    """新規の i8 だけが 32 KiB になり、既存の DB は形式もページサイズも変わらず全件を読み直せる。DB の増分は見積もりに収まる。"""
    rng = random.Random(20260101)
    items = [(f"key-{i}", array("f", (rng.uniform(-1, 1) for _ in range(DIM)))) for i in range(ROWS)]
    path = cache._embed_cache_f32_path(WORLD) if kind == "f32" else cache._embed_cache_i8_path(WORLD)
    if existing:  # 製品の接続は page_size を選べないため、変更前の DB は直接作る
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute(f"PRAGMA page_size={existing}")
            conn.execute(f"CREATE TABLE {table} (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
            conn.executemany(f"INSERT INTO {table} VALUES (?, ?)", [(k, blob(kind, v)) for k, v in items[:SEEDED]])
    assert_estimates(row_bytes)
    seeded, before = (SEEDED, path.stat().st_size) if existing else (0, 0)
    for start in range(seeded, ROWS, BATCH):
        cache._embed_cache_write_batch(WORLD, dict(items[start:start + BATCH]))
    assert path.stat().st_size - before <= (ROWS - seeded) * row_bytes, "DB の増分が見積もりを超えました"
    assert [p.name for p in tmp_path.glob("*.sqlite3")] == [path.name], "想定外のキャッシュ DB があります"
    with closing(cache._embed_cache_connect(WORLD, create=False)) as conn:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        assert (conn.kind, page_size) == (kind, expected), "形式かページサイズが想定と違います"
        stored, loaded = conn.execute(f"SELECT key, vec FROM {table}").fetchall(), {}
        cache._read_vectors(conn, [k for k, _ in items], DIM, loaded)
    assert {k: bytes(v) for k, v in stored} == {k: blob(kind, v) for k, v in items}, "保存値が一致しません"
    assert {k: array("b", v).tobytes() for k, v in loaded.items()} == {k: blob("i8", v) for k, v in items}
    assert_estimates(row_bytes)


def test_empty_cache_uses_new_page_estimate(tmp_path):
    cache._embed_cache_i8_path(WORLD).touch()
    assert_estimates(NEW_ROW_BYTES)
    with closing(cache._embed_cache_connect(WORLD, create=True)) as conn:
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 32768
        assert 0 < conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] <= 125
