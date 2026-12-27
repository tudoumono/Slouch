"""書庫の展開後も原本と索引の明細を混同しない。"""
import copy
import socket

import pytest

from sherpa.ingest import initial_space as target


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """通信を禁止し、Excel の実測を止める。"""
    monkeypatch.setattr(target.disk_estimate.ocr_routes, "ocr_enabled", lambda: False)
    def refuse(*args, **kwargs):
        raise AssertionError("テスト中に通信しようとしました")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    # 合成ファイルは本物の xlsx ではないため、実測せず係数見積もりに倒す。
    monkeypatch.setattr(target, "_measure_one", lambda *args, **kwargs: None)


def _entry(size):
    """明細の 1 件分（更新時刻・変更時刻・容量）を合成する。"""
    return (1_700_000_000_000_000_000, 1_700_000_000_000_000_001, size)


def _write(root, files):
    """指定した容量の合成ファイルを展開先に作る。"""
    for rel, size in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    return root


def _sizes(index):
    return {name: values[2] for name, values in index.items()}


def test_collects_direct_and_expanded_non_archives(tmp_path):
    """直置きと展開済みの非書庫が、どちらも明細に入る。"""
    manifest = {"memo.txt": _entry(11), "docs/scan.pdf": _entry(22),
                "pack.zip": _entry(1000), "sub/logs.tgz": _entry(2000)}
    expanded = {"pack.zip/a.xlsx": 33, "pack.zip/deep/b.txt": 44, "sub/logs.tgz/c.txt": 55}
    root = _write(tmp_path / "archives", expanded)
    index = {}

    assert target._expanded_counts(manifest, root, index_manifest=index) is not None
    assert _sizes(index) == {"memo.txt": 11, "docs/scan.pdf": 22, **expanded}


def test_excludes_archives_and_nested_archives(tmp_path):
    """書庫本体と入れ子の書庫は、明細に入らない。"""
    manifest = {"pack.zip": _entry(1000), "memo.txt": _entry(11)}
    root = _write(tmp_path / "archives", {
        "pack.zip/inner.zip": 66, "pack.zip/deep/inner.tar.gz": 77, "pack.zip/b.txt": 44})
    index = {}

    target._expanded_counts(manifest, root, index_manifest=index)
    assert _sizes(index) == {"memo.txt": 11, "pack.zip/b.txt": 44}


def test_keeps_both_xlsx_with_same_name(tmp_path):
    """直置きと書庫内に同名の xlsx があっても、両方が残る。"""
    manifest = {"a.xlsx": _entry(10), "pack.zip": _entry(1000)}
    root = _write(tmp_path / "archives", {"pack.zip/a.xlsx": 33})
    index = {}

    target._expanded_counts(manifest, root, index_manifest=index)
    assert _sizes(index) == {"a.xlsx": 10, "pack.zip/a.xlsx": 33}


def test_does_not_modify_source_manifest(tmp_path):
    """元の明細は、集計後も出力側を消した後も変わらない。"""
    manifest = {"a.xlsx": _entry(10), "pack.zip": _entry(1000)}
    before = copy.deepcopy(manifest)
    root = _write(tmp_path / "archives", {"pack.zip/a.xlsx": 33})
    index = {}

    target._expanded_counts(manifest, root, index_manifest=index)
    assert manifest == before
    index.clear()
    assert manifest == before


def test_without_archive_leaves_index_empty(tmp_path):
    """書庫が無ければ None を返し、渡した辞書は空のままになる。"""
    manifest = {"a.xlsx": _entry(10), "memo.txt": _entry(11)}
    before = copy.deepcopy(manifest)
    # 以前の展開結果が残っていても、明細に書庫が無ければ対象にしない。
    root = _write(tmp_path / "archives", {"old.zip/stale.txt": 99})
    index = {}

    assert target._expanded_counts(manifest, root, index_manifest=index) is None
    assert index == {}
    assert manifest == before


def test_missing_extracted_root_keeps_direct_files_only(tmp_path):
    """展開できた書庫が無く展開先も無い場合は、直置きの非書庫だけが入る。"""
    manifest = {"memo.txt": _entry(11), "broken.zip": _entry(1000)}
    index = {}

    assert target._expanded_counts(manifest, tmp_path / "missing", index_manifest=index) is not None
    assert _sizes(index) == {"memo.txt": 11}


@pytest.mark.parametrize("yield_first", [False, True], ids=["at_start", "midway"])
def test_permission_error_propagates(tmp_path, monkeypatch, yield_first):
    """列挙の開始時でも途中でも、権限エラーは握りつぶさず呼び出し元へ届く。"""
    manifest = {"memo.txt": _entry(11), "pack.zip": _entry(1000)}
    before = copy.deepcopy(manifest)
    root = _write(tmp_path / "archives", {"pack.zip/b.txt": 44})

    def denied(*args, **kwargs):
        if yield_first:
            yield root / "pack.zip/b.txt", "pack.zip/b.txt"
        raise PermissionError("合成した権限エラー")

    monkeypatch.setattr(target.scope_infer, "safe_files", denied)
    with pytest.raises(PermissionError, match="合成した権限エラー"):
        target._expanded_counts(manifest, root, index_manifest={})
    assert manifest == before


def test_index_manifest_does_not_change_counting(tmp_path, monkeypatch):
    """index_manifest の有無で、集計に渡る内容は変わらない。"""
    manifest = {"a.xlsx": _entry(10), "pack.zip": _entry(1000)}
    root = _write(tmp_path / "archives", {"pack.zip/a.xlsx": 33, "pack.zip/inner.zip": 66})
    original = target.disk_estimate._add
    calls = []

    def spy(counts, *args, **kwargs):
        calls.append((args, kwargs))
        return original(counts, *args, **kwargs)

    monkeypatch.setattr(target.disk_estimate, "_add", spy)
    target._expanded_counts(manifest, root)
    without_index = calls[:]
    calls.clear()
    target._expanded_counts(manifest, root, index_manifest={})
    assert without_index and calls == without_index


def test_archive_path_collision(tmp_path):
    manifest = {"pack.zip": _entry(8), "pack.zip/a.xlsx": _entry(15)}
    root = _write(tmp_path / "archives", {"pack.zip/a.xlsx": 19})
    with pytest.raises(FileExistsError):
        target._expanded_counts(manifest, root, index_manifest={})
