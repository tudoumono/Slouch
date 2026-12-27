"""置き場がどのディスクに乗るかの判定と、ディスクごとの空きの確かめ（`sherpa.disk_estimate`）。

外部境界（`shutil.disk_usage`・docker・ES）だけを差し替え、st_dev は実ファイルで確かめる。
実害の再現: 同じディスクに乗る置き場の合算漏れ、確かめられない置き場を「足りる」と出す、の 2 点。
必要量の計算・原本の走査・実行とログは `test_disk_estimate.py`。
"""
from __future__ import annotations

import subprocess

import pytest

from sherpa import disk_estimate as de
from sherpa.es import base as es_base
from sherpa.es import indices as es_indices

GIB = de.GIB


@pytest.fixture(autouse=True)
def _no_embed_no_ocr(monkeypatch):
    monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    monkeypatch.setenv("SHERPA_OCR_ENABLED", "0")


# ---- 置き場と空き ----

def test_places_on_the_same_filesystem_are_summed_before_comparing(tmp_path, monkeypatch):
    # 派生物 6GB と一時領域 6GB は、それぞれ空き 10GB に収まるが、同じディスクなので合わせて 12GB 要る。
    monkeypatch.setattr(de.shutil, "disk_usage", lambda p: type("U", (), {"free": 10 * GIB, "total": 100 * GIB})())
    fs_a = de.fs_of(tmp_path / "derived" / "w")           # まだ無い場所は最も近い親で判定する
    fs_b = de.fs_of(tmp_path / "tmp")
    assert fs_a.key == fs_b.key and fs_a.key is not None
    other = de.Fs(("dev", -1), 500 * GIB, 600 * GIB)
    fss = {p: other for p in de.PLACES}
    fss["derived"], fss["tmp"] = fs_a, fs_b
    needs = {p: 0 for p in de.PLACES}
    needs["derived"], needs["tmp"] = 6 * GIB, 6 * GIB
    res = de.assess(needs, fss)
    assert res["status"] == "short"
    assert len(res["lines"]) == 1 and set(res["lines"][0]["places"]) == {"derived", "tmp"}
    assert res["lines"][0]["need_bytes"] == 12 * GIB


def test_different_filesystems_are_judged_separately(tmp_path):
    a, b = de.Fs(("dev", 1), 100 * GIB, 200 * GIB), de.Fs(("dev", 2), 1 * GIB, 200 * GIB)
    fss = {p: a for p in de.PLACES}
    fss["es"] = b
    needs = {p: 0 for p in de.PLACES}
    needs["derived"], needs["es"] = 10 * GIB, 5 * GIB
    res = de.assess(needs, fss)
    by = {tuple(ln["places"]): ln["status"] for ln in res["lines"]}
    assert by == {("es",): "short", ("derived",): "ok"}
    assert res["status"] == "short"


@pytest.mark.parametrize("free,expected", [
    (9 * GIB, "short"),        # 空き < 必要量
    (10 * GIB, "tight"),       # 空き == 必要量 は余裕なし
    (11 * GIB, "tight"),       # 必要量×1.2 未満
    (12 * GIB, "ok"),          # 必要量×1.2 ちょうどは十分
    (50 * GIB, "ok"),
])
def test_judge_boundaries(free, expected):
    assert de.judge(10 * GIB, free) == expected


def test_es_is_tight_when_it_would_pass_the_disk_watermark():
    fs = de.Fs(("es",), 40 * GIB, 100 * GIB)             # 取り込み後の使用率 = (60+20)/100 = 80%
    fss = {p: fs for p in de.PLACES}
    needs = {p: 0 for p in de.PLACES}
    needs["es"] = 20 * GIB
    assert de.assess(needs, fss)["status"] == "ok"
    fs2 = de.Fs(("es",), 60 * GIB, 200 * GIB)
    fss = {p: fs2 for p in de.PLACES}
    needs["es"] = 40 * GIB                                 # (140+40)/200 = 90%、空きは必要量（40＋止める下限 10）の 1.2 倍で十分に見える
    res = de.assess(needs, fss)
    assert res["status"] == "tight" and "9割" in res["lines"][0]["text"]


def test_unreadable_docker_volumes_are_reported_not_assumed_ok(monkeypatch):
    def no_docker(*a, **k):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(de.subprocess, "run", no_docker)
    monkeypatch.setattr(es_base, "_req", lambda *a, **k: (_ for _ in ()).throw(OSError("es down")))
    es_fs, neo_fs = de.docker_filesystems()
    assert es_fs.key is None and neo_fs.key is None
    fss = {p: de.Fs(("dev", 1), 500 * GIB, 600 * GIB) for p in de.PLACES}
    fss["es"], fss["neo4j"] = es_fs, neo_fs
    needs = {p: 0 for p in de.PLACES}
    needs["es"], needs["neo4j"] = 3 * GIB, 2 * GIB
    res = de.assess(needs, fss)
    assert res["status"] == "unknown"
    assert all(ln["status"] == "unknown" and ln["free_bytes"] is None for ln in res["lines"])
    assert any("確かめられません" in ln["text"] for ln in res["lines"])


def test_docker_volumes_under_the_same_docker_root_share_one_filesystem(monkeypatch):
    # ホストから中身を読めない（root 専用）ボリュームでも、ES が自分の空きを報告し、Neo4j は同じ保存先なら同じ場所とみなす。
    monkeypatch.delenv("ES_URL", raising=False)
    monkeypatch.delenv("SHERPA_ES_PORT", raising=False)
    def fake_run(cmd, **k):
        if "ps" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="127.0.0.1:9200->9200/tcp")
        paths = "".join(f"{name}\t/nonexistent-docker-root/volumes/{name}/_data\n" for name in cmd[-2:])
        return subprocess.CompletedProcess(cmd, 0, stdout=paths, stderr="")
    monkeypatch.setattr(de.subprocess, "run", fake_run)
    monkeypatch.setattr(es_indices, "fs_stats", lambda: {"total": 200 * GIB, "free": 80 * GIB})
    es_fs, neo_fs = de.docker_filesystems()
    assert es_fs.key == ("es",) and neo_fs.key == ("es",)
    assert neo_fs.free == 80 * GIB


def test_docker_volumes_in_different_roots_are_not_assumed_the_same(monkeypatch):
    mounts = {"sherpa-mvp_es": "/nonexistent-a/volumes/sherpa-mvp_es/_data",
              "sherpa-mvp_neo4j": "/nonexistent-b/volumes/sherpa-mvp_neo4j/_data"}
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    monkeypatch.delenv("ES_URL", raising=False)
    monkeypatch.delenv("SHERPA_ES_PORT", raising=False)
    monkeypatch.setattr(de.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 0, stdout=("127.0.0.1:9200->9200/tcp" if "ps" in cmd else "\n".join(f"{v}\t{mounts[v]}" for v in cmd[-2:])) + "\n", stderr=""))
    monkeypatch.setattr(es_indices, "fs_stats", lambda: {"total": 200 * GIB, "free": 80 * GIB})
    es_fs, neo_fs = de.docker_filesystems()
    assert es_fs.key == ("es",) and neo_fs.key is None


# ---- 見積もりと作り直しの始まりの確かめをそろえる ----

class _SizedEs:
    """索引 1 つ（大きさ `old`）と、データ置き場の空き・総量だけを答える偽の ES（外部境界 `_req`）。"""

    def __init__(self, old: int, free: int, total: int):
        self.name = es_base._index("w") + "-g1"
        self.old, self.free, self.total = old, free, total

    def req(self, method, path, body=None, **kw):
        if path.startswith("/_alias/"):
            return {self.name: {"aliases": {es_base._index("w"): {}}}}
        if path.startswith("/_cat/indices/"):
            return [{"index": self.name, "store.size": str(self.old), "pri.store.size": str(self.old)}]
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n1": {"fs": {"total": {"available_in_bytes": self.free, "total_in_bytes": self.total}}}}}
        return {}


def test_estimate_and_rebuild_start_agree_when_space_is_short(tmp_path, monkeypatch):
    """旧索引 20GiB・ES の空き 38GiB・総量 64GiB: 取り込み前の見積もりも、作り直しを始めるときの確かめも「足りない」。"""
    from sherpa import es_publish, store
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.pdf").write_bytes(b"p" * 1000)
    monkeypatch.setattr(es_base, "_req", _SizedEs(20 * GIB, 38 * GIB, 64 * GIB).req)
    monkeypatch.setattr(de, "_docker_mountpoints", lambda **kw: (None, None))
    monkeypatch.setattr(store, "get_world", lambda wid: {"last_manifest": {}})     # a.pdf は追加
    res = de.estimate_now(str(root), "w")
    es_line = next(ln for ln in res["lines"] if "es" in ln["places"])
    assert es_line["status"] == "short"
    assert es_publish.rebuild_space_shortfall("w") is not None


def test_estimate_keeps_the_stop_line_free_on_the_index_and_cache_disks():
    """作り直しの途中で ES・埋め込みキャッシュの置き場の空きが下限を切ると止まるので、見積もりも下限を残せるかで判定する。"""
    fss = {p: de.Fs(("dev", 1), 500 * GIB, 600 * GIB) for p in de.PLACES}
    fss["es"], fss["embed"] = de.Fs(("es",), 12 * GIB, 600 * GIB), de.Fs(("dev", 2), 10 * GIB, 600 * GIB)
    needs = {p: 0 for p in de.PLACES}
    needs["es"], needs["embed"] = 3 * GIB, GIB
    by = {tuple(ln["places"]): ln["status"] for ln in de.assess(needs, fss)["lines"]}
    assert by == {("es",): "short", ("embed",): "short"}


# ---- 配置先の特定と、確かめきれない配置の合算 ----

@pytest.mark.parametrize("setting", ["ES_URL", "SHERPA_ES_PORT"])
def test_placement_ignores_unrelated_compose_volume(tmp_path, monkeypatch, setting):
    monkeypatch.setenv(setting, "http://synthetic.invalid:19200" if setting == "ES_URL" else "19200")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, stdout="127.0.0.1:9200->9200/tcp" if "ps" in cmd else f"{cmd[-1]}\t{tmp_path}"))
    monkeypatch.setattr(es_base, "_req", _SizedEs(20 * GIB, 12 * GIB, 128 * GIB).req)
    es, _ = de.docker_filesystems()
    assert es.key == ("es",) and es.free == 12 * GIB
    assert de.local_es_filesystem() is None


def test_placement_unknown_warns_if_combined_growth_cannot_fit():
    needs = dict.fromkeys(de.PLACES, 0)
    needs.update(es=50 * GIB, embed=2 * GIB, tmp=2 * GIB)
    disks = dict.fromkeys(de.PLACES, de.Fs(("dev", 1), 64 * GIB, 128 * GIB))
    disks["es"] = de.Fs(("es",), 62 * GIB, 128 * GIB)
    result = de.assess(needs, disks, es_old=20 * GIB)
    assert result["status"] == "unknown"
    assert "64GiB" in result["lines"][0]["text"]
    disks["es"].free = 64 * GIB
    assert de.assess(needs, disks, es_old=20 * GIB)["status"] == "tight"


def test_placement_uses_one_local_docker_context_and_deadline(tmp_path, monkeypatch):
    monkeypatch.delenv("ES_URL", raising=False)
    monkeypatch.delenv("SHERPA_ES_PORT", raising=False)
    calls = []

    def docker(cmd, **kw):
        calls.append((cmd, kw["timeout"]))
        if "ps" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="127.0.0.1:9200->9200/tcp")
        return subprocess.CompletedProcess(cmd, 0, stdout="".join(f"{name}\t{tmp_path}\n" for name in cmd[-2:]))

    monkeypatch.setattr(subprocess, "run", docker)
    monkeypatch.setattr(es_base, "_req", _SizedEs(GIB, 20 * GIB, 50 * GIB).req)
    es, neo = de.docker_filesystems()
    assert all(cmd[:3] == ["docker", "--context", "default"] for cmd, _ in calls)
    assert len(calls) == 2 and 0 < calls[1][1] < calls[0][1] <= 5
    assert es.key == neo.key == de.fs_of(tmp_path).key
    calls.clear()
    monkeypatch.setenv("DOCKER_HOST", "tcp://synthetic.invalid:2375")
    es, neo = de.docker_filesystems()
    assert not calls and es.key == ("es",) and neo.key is None


def test_placement_combined_margin_is_a_warning_only():
    needs = dict.fromkeys(de.PLACES, 0)
    needs.update(es=40 * GIB, derived=50 * GIB)
    for free, expected in [(100 * GIB - 1, "unknown"), (100 * GIB, "tight"), (120 * GIB - 1, "tight"), (120 * GIB, "ok")]:
        disks = dict.fromkeys(de.PLACES, de.Fs(("dev", 1), free, 200 * GIB))
        disks["es"] = de.Fs(("es",), free, 200 * GIB)
        assert de.assess(needs, disks)["status"] == expected
