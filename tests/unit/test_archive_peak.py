"""初回の全体取り込みで、書庫の展開後に空きが足りなくなれば変換の前に止まることを確かめる。

走査・展開・保存先の空きは tmp_path 上の代役に置き換え、容量の判定と停止の流れは実物を通す。
"""
import os
import random
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa import es_publish
from sherpa.ingest.runs import full_run

MIB = 1024 * 1024


def test_low_disk_after_expansion_stops_before_conversion(tmp_path, monkeypatch):
    """展開前の判定は通り、展開後の判定で low_disk 停止し、原本の走査は 1 回のまま。"""
    source = tmp_path / "source"
    source.mkdir()
    extracted = tmp_path / "extracted"
    archive = source / "bundle.zip"
    # 圧縮率を極端に高くし、展開前の見積もりと展開後の実測に確実な差を作る。
    body = random.Random(7).randbytes(MIB // 8) + b"a" * (4 * MIB)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.txt", body)
    original = archive.read_bytes()
    assert len(original) < MIB // 4, "書庫が小さくないと、展開前後の差を確かめられない"

    events = []
    source_listings = []
    needs_seen = []

    def spy(real):
        # 原本側の列挙だけを記録する。展開先の列挙は正しい動作なので数えない。
        def wrapper(path="."):
            if not isinstance(path, int) and Path(os.fsdecode(path)).is_relative_to(source):
                source_listings.append(os.fsdecode(path))
            return real(path)
        return wrapper

    monkeypatch.setattr(os, "scandir", spy(os.scandir))
    monkeypatch.setattr(os, "listdir", spy(os.listdir))

    stages = []

    def progress(stage, done=None, total=None, *, label=None):
        stages.append(stage)

    def make_state(world, *args):
        return SimpleNamespace(world=world, manifest={}, reflect=True, progress=progress,
                               record=lambda status, **kw: (status, kw))

    def scan_once(rs, scan):
        events.append("走査")
        with os.scandir(source) as entries:
            rs.manifest = {e.name: [1, 1, e.stat().st_size] for e in entries}

    def expand(rs):
        events.append("展開")
        with zipfile.ZipFile(archive) as zf:
            (extracted / "bundle").mkdir(parents=True)
            (extracted / "bundle" / "doc.txt").write_bytes(zf.read("doc.txt"))

    def record_needs(needs, world, dim):
        needs_seen.append(sum(needs.get(place, 0) for place in de.PLACES))
        return needs

    def filesystems(world):
        events.append("空き判定")
        # 展開前の必要量に 1 MiB だけ余裕を持たせ、展開した分は実際のディスクと同じく空きから引く。
        total = needs_seen[0] + es_publish.MIN_FREE_BYTES + MIB
        used = len(body) if extracted.is_dir() else 0
        return {place: de.Fs(("dev", 1), total - used, total) for place in de.PLACES}

    monkeypatch.setattr(full_run.run_state, "_RunState", make_state)
    monkeypatch.setattr(full_run, "_stage_scan", scan_once)
    monkeypatch.setattr(full_run, "_stage_archives", expand)
    monkeypatch.setattr(full_run, "_build_unpublished",
                        lambda rs: pytest.fail("空き不足なのに変換へ進んだ"))
    monkeypatch.setattr(full_run.worlds, "archives_dir", lambda world: extracted)
    monkeypatch.setattr(de.disk_estimate_dim, "embed_dim", lambda world, *, probe: (1024, True))
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda: False)
    monkeypatch.setattr(de, "initial_cache_linked", lambda: False)
    monkeypatch.setattr(de, "registration_cache_needs", record_needs)
    monkeypatch.setattr(de, "place_filesystems", filesystems)

    status, info = full_run._run_locked_body_impl(
        "w", replace_row=None, reflect=True, created_by="admin", initial_registration=True)

    assert events == ["走査", "空き判定", "展開", "空き判定"], "展開の前後で 1 回ずつ判定する"
    assert set(stages) == {"scanning"}, "容量の確認の進み具合は走査の段に出し、変換の段へ進めない"
    assert needs_seen[0] < needs_seen[1],"展開後は実測に基づく必要量で判定し直す"
    assert status == "failed", "空き不足の回は失敗として記録する"
    assert info["interrupted"] is True, "途中停止として記録する"
    assert info["stop"]["stop_reason"] == "low_disk", "停止理由は空き不足にする"
    assert any(flag["reason"].startswith("initial_space:") for flag in info["stop"]["flags"]), \
        "初回の容量判定による停止だと分かる理由を残す"

    assert source_listings == [str(source)], "展開後の再判定で原本を走査し直さない"
    assert archive.read_bytes() == original, "原本の書庫を書き換えない"
    assert (extracted / "bundle" / "doc.txt").stat().st_size == len(body), "展開は終わっている"
