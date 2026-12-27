"""旧形式の表（.xls）が、変換後の容量の再判定から漏れることの合成再現。

.xls は展開前・展開後とも係数だけで見積もるため、行数の多い表の不足に気付けるのは変換後の再判定だけになる。
同じ断片数の .xlsx を対照に置き、試験の組み立て自体が不足を検出できることも確かめる。
"""
import math
import socket

import pytest

from sherpa import disk_estimate, es_publish
from sherpa.es import doc_chunks, initial_volume
from sherpa.ingest import background, initial_space

WORLD = "synthetic"
DIM = 8
SIZE = 3 * 1024 * 1024
ROWS = 60_000  # .xls の 1 シートの上限 65,536 行に収まる件数
TEXT = "x" * 200
GROUP = 20

CONTROL = "book.xlsx"
LEGACY = ["book.xls", "pack.zip/book.xls"]


def _records(name):
    for i in range(ROWS):
        yield f"{name}#{i}", {"doc_id": name, "text": TEXT}, TEXT, i % GROUP != 0


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("試験中の通信は禁止")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda: False)
    monkeypatch.setattr(disk_estimate.disk_estimate_dim, "deferred_without_vectors", lambda _world: False)
    monkeypatch.setattr(disk_estimate, "_uses_large_cache_pages", lambda _world: True)
    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records",
                        lambda _world, doc, *_args, **_kwargs: (_records(doc["name"]), None))


def _inputs(name):
    return {name: (0, 0, SIZE)}, [{"name": name, "state": "ok", "doctype": ""}]


@pytest.mark.parametrize("name", LEGACY)
def test_legacy_premise(name):
    """前提: .xls は係数だけで見積もる旧形式の族に入る。"""
    assert disk_estimate.family_of(name, *disk_estimate._family_sets()) == "legacy"


@pytest.mark.parametrize("name", [CONTROL, *LEGACY])
def test_adjust_covers_actual_text(name, tmp_path):
    """補正後の索引の必要量は、少なくとも実際の本文の量のピークを下回らない。"""
    manifest, docs = _inputs(name)
    needs = disk_estimate.manifest_needs(manifest, DIM)
    out = initial_volume.adjust(WORLD, docs, tmp_path, frozenset({".xls", ".xlsx"}), manifest, DIM, needs)

    assert out["es"] >= math.floor(ROWS * len(TEXT) * disk_estimate._ES_PEAK_FACTOR)


@pytest.mark.parametrize("name", [CONTROL, *LEGACY])
def test_staged_check_stops_when_only_coefficient_fits(name, tmp_path, monkeypatch):
    """係数の見積もりだけが収まる空きでは、索引を作る前に容量不足で止まる。"""
    manifest, docs = _inputs(name)
    needs = disk_estimate.registration_cache_needs(disk_estimate.manifest_needs(manifest, DIM), WORLD, DIM)
    total = 100 * disk_estimate.GIB
    reserve = max(es_publish.MIN_FREE_BYTES, total // 10 + 1)
    free = needs["es"] + needs["embed"] + reserve + disk_estimate.MB
    disk = disk_estimate.Fs(("dev", 1), free, total)
    monkeypatch.setattr(disk_estimate, "place_filesystems",
                        lambda _world: {place: disk for place in disk_estimate.PLACES})
    monkeypatch.setattr(es_publish.indices, "_es_free_bytes", lambda: free)

    # 想定外の例外も LowDiskStop に変わるため、容量の判定そのものが止めたことを記録する。
    stopped = []
    check = initial_space.check_capacity

    def spy(*args, **kwargs):
        try:
            return check(*args, **kwargs)
        except background.LowDiskStop:
            stopped.append(True)
            raise

    monkeypatch.setattr(initial_space, "check_capacity", spy)
    estimate = es_publish.RebuildEstimate(WORLD, manifest, initial=True)
    with es_publish.watch_rebuild(estimate), pytest.raises(background.LowDiskStop):
        es_publish.check_staged_volume(WORLD, {"dim": DIM}, docs, tmp_path, frozenset({".xls", ".xlsx"}))
    assert stopped == [True]
