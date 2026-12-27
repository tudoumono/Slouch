from __future__ import annotations

import errno
import io
import json
import os
import tarfile
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from sherpa.ingest import archive_extract as ax

WORLD = "lowdisk"
MEMBER = "docs/readme.txt"
CAPACITY = [errno.ENOSPC, errno.EDQUOT]
NAMES = ["book.zip", "book.tar.gz"]


def _os_error(code: int) -> OSError:
    return OSError(code, os.strerror(code))


class _FailingFile(io.BytesIO):
    """書き込むと必ず指定の errno で失敗するファイル。"""

    def __init__(self, code: int):
        super().__init__()
        self._code = code

    def write(self, data):
        raise _os_error(self._code)


def _write_archive(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    if path.name.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(MEMBER, data)
        return
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo(MEMBER)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def _inject(m, env, stage: str, code: int) -> None:
    """指定した段階の入出力だけを失敗させる。それ以外は本物へ通す。"""
    real_open, real_rename = Path.open, Path.rename

    def fail(*args, **kwargs):
        raise _os_error(code)

    def fake_open(self, mode="r", *args, **kwargs):
        if "w" in mode and self.is_relative_to(env.work):
            real_open(self, mode, *args, **kwargs).close()   # 書きかけのファイルが残る状況を再現する
            return _FailingFile(code)
        return real_open(self, mode, *args, **kwargs)

    def fake_rename(self, target):
        retiring = stage == "retire" and Path(target).name.endswith(".retired")
        publishing = stage == "publish" and self.name.endswith(".staging")
        if retiring or publishing:
            raise _os_error(code)
        return real_rename(self, target)

    owner, attr, fake = {
        "hash": (ax.file_hash, "sha256_hex", fail),
        "write": (Path, "open", fake_open),
        "retire": (Path, "rename", fake_rename),
        "publish": (Path, "rename", fake_rename),
        "manifest": (ax.json_io, "write_json_atomic", fail),
    }[stage]
    m.setattr(owner, attr, fake)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """保存先を tmp_path へ隔離し、行の記録（replace_rows）を呼び出し履歴に置き換える。"""
    root, derived = tmp_path / "kb" / WORLD, tmp_path / "derived" / WORLD
    archives, work = derived / "archives", derived / "archives_work"
    manifest = derived / "archive_manifest.json"
    root.mkdir(parents=True)
    derived.mkdir(parents=True)
    for name, path in {"world_dir": root, "derived_dir": derived, "archives_dir": archives,
                       "archives_work_dir": work, "archive_manifest_path": manifest}.items():
        monkeypatch.setattr(ax.worlds, name, lambda world_id, _path=path: _path)

    events: list[tuple[str, tuple]] = []
    for name in ("before_swap", "after_old_removed", "mark_failed"):
        monkeypatch.setattr(ax.replace_rows, name,
                            lambda *args, _name=name, **kwargs: events.append((_name, args)))
    monkeypatch.setattr(ax.replace_rows, "settings_sig", lambda *args, **kwargs: "sig")
    monkeypatch.setattr(ax.substage, "step", lambda *args, **kwargs: nullcontext())
    row = SimpleNamespace(world=WORLD, ingest_no=1)
    return SimpleNamespace(root=root, archives=archives, work=work, manifest=manifest,
                           events=events, sync=lambda: ax.sync_step(WORLD, row=row))


def _extracted(env, name: str) -> str:
    return (env.archives / name / MEMBER).read_text(encoding="utf-8")


def _entry(env, name: str) -> dict:
    return json.loads(env.manifest.read_text(encoding="utf-8"))[name]
