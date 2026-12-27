"""保存の確認が自分の側のキャッシュだけを見る試験（SQLite は一時フォルダの本物・別の側は偽物・外部へは送らない）。"""
from array import array
from types import SimpleNamespace

import pytest

from sherpa.es import embed_cache, embed_fill
from sherpa.publication import cache

EC = {"provider": "ollama", "url": "http://embed.invalid", "model": "m", "key": "dummy", "dim": 4, "batch": 8}
VEC = [1.0, 0.5, 0.25, 0.125]
QVEC = array("b", [64, 32, 16, 8])


@pytest.fixture
def other_side(monkeypatch, tmp_path):
    """別の側には、聞かれたキーが必ずある。`asked` は問い合わせられたキー。"""
    state = SimpleNamespace(asked=[])

    def copy_missing(world, keys, dim):
        state.asked.extend(keys)
        return {key: QVEC for key in keys}

    monkeypatch.setattr(embed_cache.worlds, "semantic_dir", lambda world: tmp_path)
    monkeypatch.setattr(cache, "copy_missing", copy_missing)
    return state


def test_rebuild_stops_when_the_write_is_lost_even_if_the_other_side_has_it(other_side, monkeypatch):
    embed_cache._embed_cache_write_batch("w", {"old": VEC}, {"old": QVEC})   # DB は読めるが、今回の分だけが無い
    monkeypatch.setattr(embed_cache, "_embed_cache_write_batch", lambda *a: None)

    with pytest.raises(embed_fill.EmbedCacheWriteFailed):
        embed_fill._save_group("w", EC, {"a": VEC}, {"a": QVEC}, True)
    assert embed_cache._lookup_local("w", ["old", "a"], 4, in_use=False) == {"old": QVEC}
    assert other_side.asked == []


def test_rebuild_continues_when_the_write_is_read_back_locally(other_side):
    assert embed_fill._save_group("w", EC, {"a": VEC}, {"a": QVEC}, True) == {"a": VEC}
    assert embed_cache._lookup_local("w", ["a"], 4, in_use=False) == {"a": QVEC}
    assert other_side.asked == []
