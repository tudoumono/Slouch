"""初回の変換後の容量確認。"""
import socket
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate, es_publish, worlds
from sherpa.es import initial_volume
from sherpa.ingest import background

WORLD = "synthetic-a"
OTHER_WORLD = "synthetic-b"
MANIFEST = {"合成資料.xlsx": (0, 0, 1)}
DOCS = [{"name": "合成資料.xlsx"}]
RAG_EXTS = frozenset({".xlsx"})
EC = {"dim": 8}

# 予備容量を単位にし、MIN_FREE_BYTES が変わっても各境界の大小関係を保つ。
UNIT = es_publish.MIN_FREE_BYTES
BASE_ES, EXTRA_ES = 2 * UNIT, UNIT
BASE_EMBED, EXTRA_EMBED = UNIT, UNIT
AMPLE = 1000 * UNIT
ES_NEED = es_publish.space_need(0, BASE_ES + EXTRA_ES)
CACHE_NEED = BASE_EMBED + EXTRA_EMBED


@pytest.fixture
def env(monkeypatch, tmp_path):
    """空き容量・見積もり・補正をすべて合成値に差し替え、外部通信を禁止する。"""
    state = SimpleNamespace(
        es_free=AMPLE, cache_free=AMPLE, es_key="es-fs", cache_key="cache-fs",
        adjust_calls=[], es_probes=0, derived=tmp_path / "derived",
    )

    def no_network(*args, **kwargs):
        raise AssertionError("外部通信は禁止")

    def manifest_needs(items, dim, **kwargs):
        return {"derived": 0, "embed": BASE_EMBED if dim else 0, "es": BASE_ES, "neo4j": 0, "ocr": 0}

    def adjust(world, docs, derived, rag_exts, manifest, dim, needs):
        state.adjust_calls.append((world, docs, derived, rag_exts, manifest, dim))
        return {**needs, "es": needs["es"] + EXTRA_ES,
                "embed": needs["embed"] + (EXTRA_EMBED if dim else 0)}

    def es_free_bytes():
        state.es_probes += 1
        return state.es_free

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(disk_estimate, "manifest_needs", manifest_needs)
    monkeypatch.setattr(disk_estimate, "registration_cache_needs", lambda needs, world, dim: dict(needs))
    monkeypatch.setattr(
        disk_estimate, "fs_of", lambda path: SimpleNamespace(key=state.cache_key, free=state.cache_free))
    monkeypatch.setattr(
        disk_estimate, "local_es_filesystem", lambda: SimpleNamespace(key=state.es_key, free=state.es_free))
    monkeypatch.setattr(worlds, "semantic_dir", lambda world: tmp_path / "semantic" / world)
    monkeypatch.setattr(es_publish.indices, "_index_meta_read", lambda world: (None, False))
    monkeypatch.setattr(es_publish.indices, "_es_free_bytes", es_free_bytes)
    monkeypatch.setattr(initial_volume, "adjust", adjust)
    monkeypatch.setattr(disk_estimate, "place_filesystems", lambda world: {
        "es": disk_estimate.Fs((state.es_key,), state.es_free or 0),
        "embed": disk_estimate.Fs((state.cache_key,), state.cache_free),
    })
    return state


def _initial():
    return es_publish.RebuildEstimate(WORLD, MANIFEST, initial=True)


def _check_staged(env, ec):
    return es_publish.check_staged_volume(WORLD, ec, DOCS, env.derived, RAG_EXTS)


def _share_filesystem(env, free):
    env.es_key = env.cache_key = "shared-fs"
    env.es_free = env.cache_free = free


@pytest.mark.parametrize("ec, dim", [(None, 0), (EC, 8)])
@pytest.mark.parametrize("ext", ["xlsx", "docx", "PPTX"])
def test_adjust_receives_staged_inputs(env, ec, dim, ext):
    """補正には、ステージ済みの文書・明細・次元がそのまま渡る。"""
    name = f"合成資料.{ext}"
    docs, manifest = [{"name": name}], {name: (0, 0, 1)}
    with es_publish.watch_rebuild(es_publish.RebuildEstimate(WORLD, manifest, initial=True)):
        es_publish.check_staged_volume(WORLD, ec, docs, env.derived, RAG_EXTS)
    assert env.adjust_calls == [(WORLD, docs, env.derived, RAG_EXTS, manifest, dim)]


@pytest.mark.parametrize("ec", [None, EC])
def test_es_shortage_found_only_after_adjust_stops(env, ec):
    """補正で増えた分だけ ES が足りなければ、次元の有無によらず止まる。"""
    env.es_free = ES_NEED - 1
    with es_publish.watch_rebuild(_initial()):
        # 補正前の見積もりでは足りるので、停止の原因は増えた分に限られる。
        es_publish.check_rebuild_start(WORLD, ec)
        with pytest.raises(background.LowDiskStop):
            _check_staged(env, ec)
    assert len(env.adjust_calls) == 1


@pytest.mark.parametrize("ec", [None, EC])
def test_unknown_es_free_stops(env, ec):
    """ES の空きを取得できなければ、足りるとみなさずに止まる。"""
    env.es_free = None
    with es_publish.watch_rebuild(_initial()), pytest.raises(background.LowDiskStop):
        _check_staged(env, ec)


def test_exact_es_boundary_without_vectors_passes(env):
    """ベクトルが無ければキャッシュ側の空きは問わず、ES がぴったりなら通る。"""
    _share_filesystem(env, ES_NEED)
    env.cache_free = 0
    with es_publish.watch_rebuild(_initial()):
        _check_staged(env, None)
        es_publish.check_first_embedding(WORLD)
    assert len(env.adjust_calls) == 1


def test_shared_filesystem_shortage_including_cache_stops(env):
    """ES とキャッシュが同じ FS なら、合算で 1 バイト足りないだけでも止まる。"""
    _share_filesystem(env, ES_NEED + CACHE_NEED - 1)
    # キャッシュの合算をどちらの関数で判定しても、埋め込み開始前に止まればよい。
    with es_publish.watch_rebuild(_initial()), pytest.raises(background.LowDiskStop):
        _check_staged(env, EC)
        es_publish.check_first_embedding(WORLD)
    assert len(env.adjust_calls) == 1


def test_shared_filesystem_exact_boundary_passes(env):
    """同じ FS でも、合算した必要量とぴったり同じ空きがあれば通る。"""
    _share_filesystem(env, ES_NEED + CACHE_NEED)
    with es_publish.watch_rebuild(_initial()):
        _check_staged(env, EC)
        es_publish.check_first_embedding(WORLD)
    assert len(env.adjust_calls) == 1


def test_separate_filesystems_exact_boundary_passes(env):
    """別の FS なら合算せず、それぞれの必要量とぴったり同じ空きで通る。"""
    env.es_free = ES_NEED
    env.cache_free = CACHE_NEED + UNIT
    with es_publish.watch_rebuild(_initial()):
        _check_staged(env, EC)
        es_publish.check_first_embedding(WORLD)
    assert len(env.adjust_calls) == 1


@pytest.mark.parametrize("world, options", [(WORLD, {}), (OTHER_WORLD, {"initial": True})])
def test_non_target_rebuild_does_nothing(env, world, options):
    """通常更新と別 world の監視中は、空きが無くても補正も確認もしない。"""
    env.es_free = env.cache_free = 0
    estimate = es_publish.RebuildEstimate(world, MANIFEST, **options)
    with es_publish.watch_rebuild(estimate):
        assert _check_staged(env, EC) is None
    assert (env.adjust_calls, env.es_probes) == ([], 0)
    assert (estimate.dim, estimate.need, estimate.cache) == (None, 0, 0)


def test_outside_watch_does_nothing(env):
    """監視に入る前と抜けた後は、空きが無くても何もしない。"""
    env.es_free = env.cache_free = 0
    assert _check_staged(env, EC) is None
    with es_publish.watch_rebuild(_initial()):
        pass
    assert _check_staged(env, EC) is None
    assert (env.adjust_calls, env.es_probes) == ([], 0)


def test_initial_defer_preserves_model_without_reserving_new_vectors(env, monkeypatch):
    from sherpa import disk_estimate_dim

    monkeypatch.setattr(disk_estimate_dim, "deferred_without_vectors", lambda world: world == WORLD)
    estimate = _initial()
    _share_filesystem(env, ES_NEED)
    with es_publish.watch_rebuild(estimate):
        assert estimate.required(EC) == es_publish.space_need(0, BASE_ES)
        assert estimate.cache == 0
        _check_staged(env, EC)
        assert estimate.required(EC) == ES_NEED
        assert estimate.cache == 0
    assert EC["dim"] == 8
    assert env.adjust_calls[0][-1] == 0
    assert es_publish.RebuildEstimate(WORLD, MANIFEST).planned_dim(EC) == 8
