"""止まった取り込みの再実行で、確かめられる変換済みの成果だけを使い、原本を余分に読まないことを固定する。

設計: docs/design/rag.md「変換結果の保存と戻し」
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from sherpa import json_io, scope_infer, worlds
from sherpa.ingest.derived import conv_cache, guards, publish
from tests._replace_row import offline_row
from tests.unit.test_convcache_perfile_resume import (
    _new_world,
    _snapshot_layers,
    _wrap_convert_with_arms,
    _write_fixture_files,
)
from test_encrypted_sources_and_asset_skip import _encrypted_samples
from test_legacy_prefetch import _install, _lines, _src

W = "resume-converted"


class _Killed(BaseException):
    """プロセスの強制終了の代わり（1 件ごとの `except Exception` に捕まらない）。"""


def _build(source: Path, world: str = W, **kw) -> dict:
    report = publish.build_derived(source, worlds.derived_md_dir(world), world_sig="s1", row=offline_row("w"), **kw)
    assert report.get("error") is None, report
    return report


def _slot(rel: str) -> tuple[Path, Path]:
    return conv_cache._conv_cache_slot(conv_cache._conv_cache_root_for(worlds.derived_md_dir(W)), rel)


@pytest.fixture
def full_reads(monkeypatch) -> list[str]:
    """変換の前の照合のために、原本を最後まで読んだ資料。"""
    names: list[str] = []
    real = conv_cache._conv_cache_content_hash
    monkeypatch.setattr(conv_cache, "_conv_cache_content_hash", lambda rp: names.append(Path(rp).name) or real(rp))
    return names


def test_resume_converts_only_what_is_not_safely_saved(tmp_path, monkeypatch):
    """保存の途中で止まった後、変更・削除・破損・書きかけ・未着手を見分け、残りだけを変換する。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", "1")   # 子プロセスの変換は数えられない
    source = _new_world(tmp_path, monkeypatch, W)
    _write_fixture_files(source, ["a_keep.xlsx", "b_changed.xlsx", "c_torn.xlsx", "d_gone.xlsx", "e_half.xlsx", "f_rest.xlsx"])
    calls = _wrap_convert_with_arms(monkeypatch)
    write = json_io.write_json_atomic

    def killed_before_the_key(path, *args, **kw):
        if Path(path).name == "e_half.xlsx.key.json":
            raise _Killed
        return write(path, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(json_io, "write_json_atomic", killed_before_the_key)
        with pytest.raises(_Killed):
            _build(source)
    assert _slot("e_half.xlsx")[1].is_dir() and not _slot("e_half.xlsx")[0].exists()
    assert not worlds.derived_md_dir(W).exists()

    _write_fixture_files(source.parent, ["new.xlsx"])
    shutil.move(source.parent / "new.xlsx", source / "b_changed.xlsx")
    chunks = _slot("c_torn.xlsx")[1] / "rag" / "c_torn.xlsx.rag_chunks.jsonl"
    data = chunks.read_bytes()
    chunks.write_bytes(data[:len(data) // 2])
    (source / "d_gone.xlsx").unlink()
    calls.clear()

    report = _build(source)

    assert calls == ["b_changed.xlsx", "c_torn.xlsx", "e_half.xlsx", "f_rest.xlsx"]
    assert report["conversion_metrics"]["cache_restored"] == 1
    assert not _slot("d_gone.xlsx")[0].exists() and not _slot("d_gone.xlsx")[1].exists()

    reference = _new_world(tmp_path, monkeypatch, "resume-reference")
    for original in source.iterdir():
        shutil.copyfile(original, reference / original.name)
    _build(reference, "resume-reference")
    assert _snapshot_layers(W) == _snapshot_layers("resume-reference")


@pytest.mark.skipif(os.geteuid() == 0, reason="root は読めないフォルダを作れない")
@pytest.mark.parametrize("walk_at", ["live", "while_hidden", "before_hidden"])
def test_an_unreadable_folder_does_not_discard_its_converted_work(tmp_path, monkeypatch, walk_at):
    """共有フォルダの一部が読めない回は成果を消さず、読めるようになれば変換せずに使う。消えた原本の分は次に消す。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", "1")
    source = _new_world(tmp_path, monkeypatch, W)
    hidden = source / "sub"
    hidden.mkdir()
    _write_fixture_files(source, ["a.xlsx", "sub/b.xlsx"])
    calls = _wrap_convert_with_arms(monkeypatch)
    _build(source)
    layers = _snapshot_layers(W)
    calls.clear()

    def snapshot():
        skipped: dict = {}
        files = list(scope_infer.safe_files(source, skipped=skipped))
        return scope_infer.WalkSnapshot.from_walk(source, files, skipped)

    walk = snapshot() if walk_at == "before_hidden" else None
    hidden.chmod(0)
    try:
        if walk_at == "while_hidden":
            walk = snapshot()
        _build(source, walk=walk)
    finally:
        hidden.chmod(0o755)
    assert _slot("sub/b.xlsx")[0].is_file()

    _build(source)
    assert calls == []
    assert _snapshot_layers(W) == layers

    (hidden / "b.xlsx").unlink()
    _build(source)
    assert not _slot("sub/b.xlsx")[0].exists()


def test_known_unconvertible_originals_are_not_read_in_full(tmp_path, monkeypatch, full_reads):
    """パスワード付きと確かめ済みの原本と、大きさの上限を超えた原本は、照合のために読まない。変わった原本は読む。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", "2")   # 先読みの計画を通す
    monkeypatch.setattr(guards, "_OFFICE_FILE_CAP_BYTES", 100_000)
    source = _new_world(tmp_path, monkeypatch, W)
    _write_fixture_files(source, ["a.xlsx"])
    (source / "big.xlsx").write_bytes(b"PK\x03\x04" + b"0" * 200_000)
    (source / "locked.xlsx").write_bytes(_encrypted_samples()["enc.docx"])
    failures = [{"doc": "big.xlsx", "reason": "size_exceeded"}, {"doc": "locked.xlsx", "reason": "password_protected"}]

    assert _build(source)["conversion_failures"] == failures
    assert "big.xlsx" not in full_reads
    layers = _snapshot_layers(W)
    full_reads.clear()

    assert _build(source)["conversion_failures"] == failures
    assert full_reads == []
    assert _snapshot_layers(W) == layers

    _write_fixture_files(source, ["locked.xlsx"])
    report = _build(source)
    assert full_reads == ["locked.xlsx"]
    assert report["converted"] == 2 and report["conversion_failures"] == failures[:1]


def test_a_settled_legacy_failure_is_reused_without_reading_the_original(tmp_path, monkeypatch, full_reads):
    """旧形式の変換の失敗は、2 回続いた後は変換も原本の読み取りもせずに知らせを使う。"""
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    launches, _seen = _install(tmp_path, monkeypatch, workers="0")
    source = _src(tmp_path, ["good.doc", "broken.doc"], bad={"broken.doc"})
    failures = [{"doc": "broken.doc", "reason": "legacy_conversion_failed"}]
    for _ in range(2):
        assert _build(source)["legacy_conversion_failures"] == failures
    launched = len(_lines(launches))
    full_reads.clear()

    report = _build(source)

    assert report["legacy_conversion_failures"] == failures and report["converted"] == 1
    assert full_reads == [] and len(_lines(launches)) == launched
