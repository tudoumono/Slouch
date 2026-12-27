"""初回容量を判定するために別の宛先へ問い合わせない。"""
import sqlite3
from contextlib import closing

import pytest

from sherpa import embedding_choice, embeddings, store
from sherpa.es import embed_cache
from sherpa.ingest import initial_space
from sherpa.publication import binding


def _make_cache(path, state):
    path.parent.mkdir(parents=True)
    if state == "empty":
        path.touch()
        return
    table = embed_cache._EMBED_CACHE_TABLES["i8"]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE {table} (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        conn.execute(f"INSERT INTO {table}(key, vec) VALUES (?, ?)", ("sample", bytes(1024)))
    if state == "unreadable":
        with path.open("r+b") as stream:
            stream.write(bytes(16))  # SQLite の識別子を壊す


@pytest.mark.parametrize(("choice", "cache", "dim", "expected"), [
    ("normal", None, 1024, (1024, True)),
    ("normal", None, None, (embeddings.EMBED_DIM_MAX, False)),
    ("defer", None, 1024, (0, True)),
    ("defer", "empty", 1024, (0, True)),
    ("defer", "empty", None, (0, True)),
    ("defer", "saved", 1024, (1024, True)),
    ("defer", "saved", None, (embeddings.EMBED_DIM_MAX, False)),
    ("defer", "unreadable", 1024, (1024, True)),
])
def test_registration_uses_selected_dimension(monkeypatch, tmp_path, choice, cache, dim, expected):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.setattr(store, "get_system_settings", lambda: pytest.fail("別の割り当てを参照"))
    slot = {"slot": "B", "settings": {"provider": "infinity", "model": "sample", "dimensions": dim}}

    with binding.select("w", slot), embedding_choice.selected(choice):
        if cache:
            _make_cache(embed_cache._embed_cache_i8_path("w"), cache)
        if cache == "unreadable":
            # 期待値が saved と同じため、読めない状態になっていることを先に確かめる。
            with pytest.raises(OSError):
                embed_cache._has_vectors("w")
        assert initial_space._registration_dim("w") == expected
