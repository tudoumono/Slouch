import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from test_disk_placement import _SizedEs

from sherpa import worlds
from sherpa.es import base
from sherpa.publication import runtime

GIB = 1 << 30


@pytest.mark.parametrize("placement,local,es_free,expected", [
    ("same", 62 * GIB, 62 * GIB, 507),
    ("same", 64 * GIB - 1, 64 * GIB - 1, 507),
    ("same", 64 * GIB, 64 * GIB, 200),
    ("same", 64 * GIB, 64 * GIB - 1, 507),
    ("same", 64 * GIB - 1, 64 * GIB, 507),
    ("separate", 14 * GIB, 60 * GIB - 1, 507),
    ("separate", 14 * GIB, 60 * GIB, 200),
    ("separate", 14 * GIB - 1, 60 * GIB, 507),
    ("unknown", 62 * GIB, 64 * GIB, 503),
    ("unknown", 64 * GIB, 62 * GIB, 503),
    ("unknown", 64 * GIB, 64 * GIB, 200),
    ("unknown", 64 * GIB, 59 * GIB, 507),
    ("same", 64 * GIB, None, 503),
    ("same", None, 64 * GIB, 503),
])
def test_publication_peak(tmp_path, monkeypatch, placement, local, es_free, expected):
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.delenv("ES_URL", raising=False)
    live = {"slot": "A", "settings": {"dimensions": 1024}}
    target = {"slot": "B", "settings": {"dimensions": 1024}}
    cache = worlds.semantic_dir("w")
    cache.mkdir(parents=True)
    with (cache / "synthetic").open("wb") as stream:
        stream.truncate(2 * GIB)
    # 派生物の構築分 1 GiB、キャッシュ 2 GiB、旧形式の変換一時領域 1 GiB。
    with (cache.parent / "derived").open("wb") as stream:
        stream.truncate(GIB // 2)
    es = _SizedEs(20 * GIB, es_free, 128 * GIB)
    monkeypatch.setattr(base, "_req", es.req)
    mount = str(tmp_path / "es")
    stat = os.stat

    def fake_stat(path, *args, **kwargs):
        if path == mount:
            return SimpleNamespace(st_dev=stat(tmp_path).st_dev + int(placement == "separate"))
        return stat(path, *args, **kwargs)

    def usage(path):
        if local is None:
            raise OSError("unknown")
        return SimpleNamespace(free=es_free if path == mount else local, total=128 * GIB)

    monkeypatch.setattr(os, "stat", fake_stat)
    monkeypatch.setattr(shutil, "disk_usage", usage)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=int(placement == "unknown"), stdout="127.0.0.1:9200->9200/tcp" if "ps" in cmd else f"{cmd[-1]}\t{mount}"))
    items = {"synthetic.xls": [1, 1, 416 << 20, "hash"]}
    try:
        view = runtime.capacity("w", {"live": live})
        if view["free_bytes"] is not None and view["free_bytes"] < view["required_bytes"]:
            status = 507
        else:
            runtime.check_index_space("w", live, target, items)
            status = 200
    except HTTPException as exc:
        status = exc.status_code
    assert status == expected


@pytest.mark.parametrize("old,dim,free", [(0, None, 15), (1, 1024, 20), (20, None, 63)])
def test_publication_peak_includes_new_sources_and_first_vectors(tmp_path, monkeypatch, old, dim, free):
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.delenv("ES_URL", raising=False)
    live = {"slot": "A", "settings": {"dimensions": dim}}
    target = {"slot": "B", "settings": {"dimensions": 1024}}
    es = _SizedEs(old * GIB, free * GIB, 128 * GIB)
    monkeypatch.setattr(base, "_req", es.req)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=es.free, total=es.total))
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=0, stdout="127.0.0.1:9200->9200/tcp" if "ps" in cmd else f"{cmd[-1]}\t{tmp_path}"))
    items = {"synthetic.pdf": [1, 1, GIB, "hash"]}
    with pytest.raises(HTTPException) as exc:
        runtime.check_index_space("w", live, target, items)
    assert exc.value.status_code == 507
    es.free = 80 * GIB
    runtime.check_index_space("w", live, target, items)


@pytest.mark.parametrize("local,es_free", [(64 * GIB, 64 * GIB - 1), (64 * GIB - 1, 64 * GIB)])
def test_same_disk_preview_uses_lower_free(local, es_free):
    from sherpa import disk_estimate as de

    disks = {p: de.Fs(("dev", 1), local, 128 * GIB) for p in de.PLACES}
    disks["es"].free = es_free
    needs = {"derived": GIB, "embed": 2 * GIB, "tmp": GIB, "es": 50 * GIB}
    line, = de.assess(needs, disks, es_old=20 * GIB)["lines"]
    assert line["need_bytes"] == 64 * GIB
    assert line["free_bytes"] == min(local, es_free)
    assert line["status"] == "short" and "1バイト不足" in line["text"]
