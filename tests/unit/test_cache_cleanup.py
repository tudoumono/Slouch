from pathlib import Path

import pytest

from sherpa.ingest.derived import conv_cache


def test_cleanup_continues_after_first_error(tmp_path, monkeypatch):
    first, second, assets = (tmp_path / p for p in ("first", "second", "images"))
    first.touch()
    second.touch()
    assets.mkdir()
    real = Path.unlink

    def unlink(path, **kwargs):
        if path == first:
            raise PermissionError("denied")
        real(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(conv_cache.RestoreCleanupError) as caught:
        conv_cache._remove_restored((first, second), assets)
    assert isinstance(caught.value.__cause__, PermissionError)
    assert first.exists()
    assert not second.exists()
    assert not assets.exists()


def test_partial_asset_removal_stops_restore(tmp_path, monkeypatch):
    assets = tmp_path / "images"
    assets.mkdir()
    (assets / "kept").touch()

    def fail(path):
        raise FileNotFoundError("missing child")

    monkeypatch.setattr(conv_cache.shutil, "rmtree", fail)
    with pytest.raises(conv_cache.RestoreCleanupError):
        conv_cache._remove_restored((), assets)


def test_lookup_rejects_missing_asset(tmp_path):
    cache, rag, rel = tmp_path / "cache", tmp_path / "rag", "a.pdf"
    assets = rag / f"{rel}.assets"
    assets.mkdir(parents=True)
    for n in ("1.png", "2.png"):
        (assets / n).write_bytes(b"x")
    conv_cache._conv_cache_store(cache, rel, "k", {}, tmp_path / "md", rag, tmp_path / "ir")
    hit = conv_cache._conv_cache_lookup(cache, rel, "k")
    assert hit is not None
    (hit[1] / "rag" / f"{rel}.assets" / "1.png").unlink()
    assert conv_cache._conv_cache_lookup(cache, rel, "k") is None
