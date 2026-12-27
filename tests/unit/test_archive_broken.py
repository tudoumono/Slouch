"""展開できない zip と正常な zip が混在しても、取り込みが最後まで進むことの回帰テスト。
"""
from __future__ import annotations

import json
import struct
import zipfile
import zlib
from pathlib import Path

import pytest
from archive_fixture import _entry, _extracted, _write_archive, env

from sherpa.ingest import archive_extract as ax

GOOD = "m_good.zip"
# 列挙順に依存した取りこぼしを検出するため、正常な書庫の前後両方に置く
BAD_NAMES = ["a_bad.zip", "z_bad.zip"]
BAD_MEMBER = "docs/broken.txt"
DEFLATE64 = 9


def _write_base(path: Path) -> tuple[bytearray, int]:
    """正常なメンバーの後ろに細工対象を置いた zip を作り、内容と対象のローカルヘッダー位置を返す。"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("docs/partial.txt", "途中まで展開される本文")
        zf.writestr(BAD_MEMBER, "展開できない本文 0123456789")
        offset = zf.getinfo(BAD_MEMBER).header_offset
    return bytearray(path.read_bytes()), offset


def _write_unsupported(path: Path) -> None:
    raw, local = _write_base(path)
    central = raw.rindex(b"PK\x01\x02")
    struct.pack_into("<H", raw, local + 8, DEFLATE64)
    struct.pack_into("<H", raw, central + 10, DEFLATE64)
    path.write_bytes(raw)


def _write_corrupt_deflate(path: Path) -> None:
    raw, local = _write_base(path)
    name_len, extra_len = struct.unpack_from("<HH", raw, local + 26)
    # 先頭ブロックの種別を予約値（0b11）にすると、CRC の照合より前に必ず zlib.error になる
    raw[local + 30 + name_len + extra_len] = 0xFF
    path.write_bytes(raw)


BROKEN = [
    pytest.param(_write_unsupported, NotImplementedError, id="deflate64"),
    pytest.param(_write_corrupt_deflate, zlib.error, id="corrupt-deflate"),
]


def _make_broken(path: Path, writer, expected: type[Exception]) -> None:
    """壊れた zip を作り、BadZipFile ではなく狙った例外になることを先に確かめる。"""
    writer(path)
    with zipfile.ZipFile(path) as zf:
        assert zf.read("docs/partial.txt")
        with pytest.raises(expected):
            zf.read(BAD_MEMBER)


def _pending(env) -> Path:
    return env.manifest.with_suffix(".pending")


@pytest.fixture
def calls(monkeypatch, env):
    """展開を呼んだ書庫名と、その時点で中断記録があったかを控える。"""
    seen: list[tuple[str, bool]] = []
    real = ax.extract_archive

    def spy(archive_path, dest_dir, **kwargs):
        seen.append((kwargs["rel"], _pending(env).exists()))
        return real(archive_path, dest_dir, **kwargs)

    monkeypatch.setattr(ax, "extract_archive", spy)
    return seen


def _sync_and_check(env, bad: str, good_text: str, label: str) -> None:
    env.events.clear()
    result = env.sync()
    events = [event for event, _ in env.events]
    assert None not in result, f"{label}: 1 件の失敗で展開全体が失敗した"
    assert "mark_failed" not in events, f"{label}: 書庫単位の失敗を行の失敗にした"
    assert "after_old_removed" in events, f"{label}: 同期が最後まで進んでいない"

    assert _extracted(env, GOOD) == good_text, label
    good = _entry(env, GOOD)
    assert good["status"] == "ok", label
    assert good["extracted_count"] == 1, label
    assert "last_sync_error" not in good, label

    failed = _entry(env, bad)
    assert failed["status"] == "error", label
    assert failed["reason"], f"{label}: 失敗の理由が空"
    assert failed["extracted_count"] == 0, label
    assert failed["content_hash"] == ax.file_hash.sha256_hex(env.root / bad), label
    assert not (env.archives / bad).exists(), f"{label}: 失敗した書庫の展開物が残っている"

    manifest = json.loads(env.manifest.read_text(encoding="utf-8"))
    assert {name for name in manifest if ax.archive_kind(name)} == {GOOD, bad}, label
    assert not _pending(env).exists(), f"{label}: 中断記録が残っている"
    assert not [p for p in env.work.rglob("*") if p.is_file()], f"{label}: 作業領域に書きかけが残っている"


@pytest.mark.parametrize("bad", BAD_NAMES)
@pytest.mark.parametrize("writer, expected", BROKEN)
def test_new_broken_zip_does_not_block_good_zip(env, calls, writer, expected, bad):
    """初回から混在していても、正常側は展開され、失敗側だけが記録される。"""
    _write_archive(env.root / GOOD, "正常な本文")
    _make_broken(env.root / bad, writer, expected)

    _sync_and_check(env, bad, "正常な本文", "1 回目")
    assert sorted(calls) == sorted([(GOOD, True), (bad, True)]), "中断記録を作る前に展開した"
    good_entry = _entry(env, GOOD)

    calls.clear()
    _sync_and_check(env, bad, "正常な本文", "2 回目")
    assert GOOD not in [rel for rel, _ in calls], "変更のない正常な書庫を展開し直した"
    assert _entry(env, GOOD) == good_entry


@pytest.mark.parametrize("bad", BAD_NAMES)
@pytest.mark.parametrize("writer, expected", BROKEN)
def test_zip_updated_to_broken_drops_old_content_only(env, calls, writer, expected, bad):
    """取り込み済みの書庫が壊れた版に変わったら、その旧展開物だけが消え、正常側の更新は反映される。"""
    _write_archive(env.root / GOOD, "正常な旧版")
    _write_archive(env.root / bad, "壊れる前の本文")
    assert env.sync() == []
    assert _extracted(env, bad) == "壊れる前の本文"
    assert not _pending(env).exists()

    _write_archive(env.root / GOOD, "正常な新版")
    _make_broken(env.root / bad, writer, expected)

    calls.clear()
    _sync_and_check(env, bad, "正常な新版", "更新後 1 回目")
    assert sorted(calls) == sorted([(GOOD, True), (bad, True)]), "中断記録を作る前に展開した"

    calls.clear()
    _sync_and_check(env, bad, "正常な新版", "更新後 2 回目")
    assert GOOD not in [rel for rel, _ in calls], "変更のない正常な書庫を展開し直した"


def test_invalid_name_not_saved_as_cleanup_target(env):
    bad = "Q:A.zip"
    _write_archive(env.root / bad, "bad")
    _write_archive(env.root / GOOD, "ok")
    for _ in range(2):
        assert env.sync() == [bad]
        assert bad not in json.loads(env.manifest.read_text())
        assert _extracted(env, GOOD) == "ok"
        assert not env.manifest.with_suffix(".pending").exists()
