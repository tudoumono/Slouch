"""再開時の容量判定で、保存済みのベクトルの有無と、旧形式のキャッシュの 1 行の大きさを取り違えないこと。
キャッシュは実物の SQLite を作り、通信・空き・索引の応答だけを模擬する。"""
import hashlib
import json
import socket
import sqlite3
from array import array

import pytest

from sherpa import disk_estimate as de
from sherpa import disk_estimate_dim, embed_request, embedding_choice, es_publish
from sherpa.es import doc_chunks, embed_cache, embed_keep, initial_volume, saved_vectors
from sherpa.ingest import initial_space, resume_estimate, saved_work
from sherpa.publication import binding

WORLD = "w1"
DIM = 256
URL = "http://infinity.invalid"
EC = {"provider": "infinity", "model": "m", "url": URL, "dim": DIM}
RECORD = {"slot": "A", "id": "r1", "settings": {
    "provider": "infinity", "model": "m", "url": URL, "dimensions": DIM, "target": "t", "embed_table_max_rows": 20}}
MANIFEST = {"book.xlsx": (0, 0, 1000)}
TEXTS = [f"text {i}" for i in range(200)]
OLD_BYTES_PER_DIM = {"f32": 4, "json": 26}


@pytest.fixture(autouse=True)
def space(monkeypatch, tmp_path):
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)

    def refuse(*_args, **_kwargs):
        raise AssertionError("試験中の通信は禁止")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda: False)
    records = [(str(i), {"text": text}, text, False) for i, text in enumerate(TEXTS)]
    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", lambda *_args, **_kwargs: (iter(records), None))
    with binding.select(WORLD, RECORD):
        yield tmp_path


def _keys(texts):
    return [embed_cache._chunk_key(EC, text) for text in texts]


def _measure_dimension(monkeypatch):
    """後回しの登録と同じく、固定文だけで次元を測って控えを残す。"""
    monkeypatch.setattr(embed_request, "_embed_batch", lambda texts, *_args, **_kwargs: [[1.0] * DIM for _ in texts])
    assert embed_keep.initial_dimension(WORLD, {**EC, "dim": None}) == DIM


def _planned_dims():
    estimate = es_publish.RebuildEstimate(WORLD, MANIFEST, initial=True)
    return disk_estimate_dim.registration_dim(WORLD), estimate.planned_dim(EC)


def test_dimension_check_alone_is_not_saved_vectors(monkeypatch):
    with embedding_choice.selected("defer"):
        _measure_dimension(monkeypatch)
        path = embed_cache._embed_cache_db_path(WORLD)
        before = path.read_bytes()
        assert de.no_saved_vectors(WORLD)
        assert _planned_dims() == ((0, True), 0)
        assert path.read_bytes() == before

        embed_cache._embed_cache_write_batch(WORLD, {key: array("f", [1.0] * DIM) for key in _keys(TEXTS[:1])})
        assert not de.no_saved_vectors(WORLD)
        assert _planned_dims() == ((DIM, True), DIM)


def test_normal_registration_still_needs_every_vector(monkeypatch):
    with embedding_choice.selected("defer"):
        _measure_dimension(monkeypatch)
    assert _planned_dims() == ((DIM, True), DIM)


def _old_path(kind):
    path = {"f32": embed_cache._embed_cache_f32_path, "json": embed_cache._embed_cache_legacy_path}[kind](WORLD)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_old(kind, texts):
    vector = array("f", [1.0] * DIM)
    raw = vector.tobytes() if kind == "f32" else json.dumps(vector.tolist())
    conn = sqlite3.connect(_old_path(kind))
    with conn:
        table = embed_cache._EMBED_CACHE_TABLES[kind]
        conn.execute(f"CREATE TABLE {table} (key TEXT PRIMARY KEY, vec {'BLOB' if kind == 'f32' else 'TEXT'} NOT NULL)")
        conn.executemany(f"INSERT INTO {table} VALUES (?, ?)", [(key, raw) for key in _keys(texts)])
    conn.close()


def _break_old(kind):
    _old_path(kind).write_bytes(b"not a database" * 100)


@pytest.mark.parametrize("kind", ["f32", "json"])
def test_old_cache_rows_are_found(kind):
    _save_old(kind, [])
    assert de.no_saved_vectors(WORLD)
    _old_path(kind).unlink()
    _save_old(kind, TEXTS[:1])
    assert not de.no_saved_vectors(WORLD)


def test_unconfirmed_cache_is_not_treated_as_empty():
    assert de.no_saved_vectors(WORLD)   # ファイルが無い
    path = embed_cache._embed_cache_i8_path(WORLD)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert de.no_saved_vectors(WORLD)
    path.write_bytes(b"not a database" * 100)
    assert not de.no_saved_vectors(WORLD)
    path.unlink()
    path.mkdir()
    assert not de.no_saved_vectors(WORLD)


def _in_old_rows(size, kind):
    """i8 の行で見積もった `size` を、旧形式の行の大きさへ 1 回だけ直した値。"""
    appended = DIM * OLD_BYTES_PER_DIM[kind] + de._EMBED_CACHE_ROW_BYTES
    return -(-size * appended // de._cache_row_bytes(DIM))


def _staged():
    """変換後の見直し（`es_publish.check_staged_volume`）と同じ順の、キャッシュの必要量。"""
    needs = de.manifest_needs(MANIFEST, DIM)
    adjusted = initial_volume.adjust(
        WORLD, [{"name": "book.xlsx", "state": "ok"}], None, frozenset(), MANIFEST, DIM, needs)
    return adjusted["embed"], de.registration_cache_needs(adjusted, WORLD, DIM)["embed"]


@pytest.mark.parametrize("kind", ["f32", "json"])
def test_staged_check_uses_old_row_size_once(kind, monkeypatch):
    everything, _ = _staged()
    _save_old(kind, TEXTS[:50])
    adjusted, final = _staged()
    assert final == adjusted   # 照合できたときは直し終えている
    assert 150 * (DIM * OLD_BYTES_PER_DIM[kind] + de._EMBED_CACHE_ROW_BYTES) <= final < _in_old_rows(everything, kind)

    def fail(*_args):
        raise sqlite3.OperationalError("合成: 途中で読めない")

    with monkeypatch.context() as patch:
        patch.setattr(saved_vectors.SavedVectors, "count", fail)
        assert _staged()[1] == _in_old_rows(everything, kind)
    _break_old(kind)
    assert _staged()[1] == _in_old_rows(everything, kind)


@pytest.mark.parametrize("kind", ["f32", "json"])
def test_registration_and_resume_agree_when_unreadable(kind, monkeypatch, space):
    plain = de.manifest_needs(MANIFEST, DIM, initial=True, max_rows=20)["embed"]
    _break_old(kind)
    seen = []
    monkeypatch.setattr(initial_space, "check_capacity", lambda needs, *_args, **_kwargs: seen.append(needs["embed"]))
    monkeypatch.setattr(de, "place_filesystems", lambda _world: {})
    initial_space.check_registration(WORLD, MANIFEST, space)
    with saved_work.opened(WORLD, [20], [DIM], always=True) as work:
        survey = resume_estimate._Survey(WORLD, RECORD, MANIFEST, MANIFEST, {}, True, {}, work, True, [], frozenset())
        seen.append(resume_estimate._needs(survey, 20, DIM)["embed"])
    assert seen == [_in_old_rows(plain, kind)] * 2


@pytest.mark.parametrize("dim", [2048, 3072, 4096])   # 64 KiB ページに 7・5・3 行
def test_f32_row_covers_real_page_growth(dim):
    path, raw = _old_path("f32"), bytes(dim * 4)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA page_size=65536")
    conn.execute("CREATE TABLE kv2 (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    def size_after(numbers):
        with conn:
            conn.executemany("INSERT INTO kv2 VALUES (?, ?)", [
                ("a" * 64 + ":" + hashlib.sha1(str(i).encode()).hexdigest(), raw) for i in numbers])
        return path.stat().st_size

    before = size_after(range(30))
    grown = size_after(range(30, 330)) - before
    conn.close()
    assert grown <= 300 * de._append_row_bytes(WORLD, dim) < grown * 1.05


@pytest.mark.parametrize(("kind", "dims"), [("f32", (256, 768, 1024, 1536)), ("json", (256, 4096))])
def test_old_row_size_is_unchanged_where_pages_leave_no_gap(kind, dims):
    _save_old(kind, [])
    for dim in dims:
        assert de._append_row_bytes(WORLD, dim) == dim * OLD_BYTES_PER_DIM[kind] + de._EMBED_CACHE_ROW_BYTES


def test_update_estimate_scales_f32_once(monkeypatch):
    _save_old("f32", TEXTS[:1])
    counts = de._new_counts()
    de._add(counts, "docx", de.MB)
    monkeypatch.setattr(de.indices, "_concrete_indices", lambda _world: [])
    monkeypatch.setattr(de.disk_estimate_dim, "embed_dim", lambda _world: (DIM, True))
    monkeypatch.setattr(de.log_setup, "run_dir", lambda: None)
    monkeypatch.setattr(de.log_files, "read_policy", lambda _run_dir: {"log_max_mb": 1})
    disks = {place: de.Fs(("dev", 1), 1000 * de.GIB, 2000 * de.GIB) for place in de.PLACES}
    plain = de.compute_needs(counts, counts, mode="update", dim=DIM, max_rows=20)["embed"]
    assert de._estimate(counts, counts, WORLD, "update", disks)["needs"]["embed"] == _in_old_rows(plain, "f32")
