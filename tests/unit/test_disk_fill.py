"""不足分の作成前は公開中の索引だけを数え、同じ置き場の空きは一度だけ使う。"""
import pytest

from sherpa import disk_estimate as de
from sherpa.es import base
from sherpa.publication import binding, state


@pytest.fixture
def index(monkeypatch):
    live = {"slot": "B", "id": "sample", "status": "ready"}
    monkeypatch.setattr(state, "read", lambda world: {"live": live})
    fs = de.Fs(("dev", 1), 11 * de.GIB, 100 * de.GIB)
    monkeypatch.setattr(de, "docker_filesystems", lambda: (fs, fs))
    monkeypatch.setattr(de, "fs_of", lambda path: fs if ".publication-b" in path.parts else de.Fs(None))
    alias = base.physical_index("publication:B:w")
    responses = {
        "_count": {"count": 100_000},
        "_mapping": {"current": {"mappings": {"_meta": {"dim": 1024}}}},
        "_stats/docs,store": {"_all": {"primaries": {"docs": {"count": 200_000}, "store": {"size_in_bytes": de.GIB}}}},
    }

    def request(method, path, body=None, **kwargs):
        assert path.startswith(f"/{alias}/")
        if path.endswith("/_count"):
            assert body == {"query": {"term": {"vector_status": "missing"}}}
        return responses[path.split("/", 2)[-1]]

    monkeypatch.setattr(base, "_req", request)
    with binding.select("w", live):
        yield responses


def test_only_missing_vectors_and_rewritten_text_are_estimated(index):
    res = de.estimate_fill("w")
    assert res["status"] == "short" and res["missing"] == 100_000
    assert res["needs"] == {"embed": 100_000 * (1024 + 700),
                            "es": (de.GIB // 2 + 100_000 * 1024 * 3.5) * 2.5}
    line, = res["lines"]
    assert line["need_bytes"] == sum(res["needs"].values()) + 10 * de.GIB


@pytest.mark.parametrize("field", ["_count", "_mapping", "_stats/docs,store"])
def test_unknown_is_not_success(index, field):
    index[field] = {"_shards": {"failed": 1}}
    assert de.estimate_fill("w")["status"] == "unknown"


def test_no_missing_needs_no_additional_space(index):
    index.clear()
    index["_count"] = {"count": 0}
    index["_mapping"] = {"current": de.indices._mapping(1024, "standard")}
    assert de.estimate_fill("w")["need_bytes"] == 0


@pytest.mark.parametrize("world", [None, "w"])
def test_estimate_does_not_survive_a_destination_change(tmp_path, monkeypatch, world):
    import io
    import json
    import time
    from sherpa import llm

    root = str(tmp_path)
    live = {"id": "a", "slot": "A", "settings": {"provider": "infinity", "dimensions": 384}}
    target = {"connection": "https://example.invalid:7997", "model": "small"}
    monkeypatch.setattr(state, "read", lambda wid: {"live": live})
    system = {"ai_assignments": {"embed": target}, "ollama_allowlist": ["example.invalid:7997"],
              "ai_registry": {target["connection"]: {"kind": "infinity", "models": [
                  {"name": m, "embed": True} for m in ("small", "large")]}}}

    def send(request, timeout=None):
        model = json.loads(request.data)["model"]
        vector = [0.5] * (384 if model == "small" else 4096)
        return io.BytesIO(json.dumps({"model": model, "data": [{"index": 0, "embedding": vector}]}).encode())

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(llm, "urlopen_no_redirect", send)
    for name in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(de.store, name, lambda **kw: dict(system))
    monkeypatch.setattr(de.store, "get_world", lambda wid: {})
    monkeypatch.setattr(de.indices, "store_bytes", lambda wid: 0)
    monkeypatch.setattr(de, "docker_filesystems", lambda: (de.Fs(None), de.Fs(None)))
    (tmp_path / "sample.pdf").write_bytes(b"sample")

    def estimate():
        for _ in range(100):
            result = de.request_estimate(root, world)
            if result["state"] != "counting":
                assert result["state"] == "ready"
                return result["needs"]["embed"]
            time.sleep(0.01)
        pytest.fail("見積もり未完了")

    small = estimate()
    assert de.latest(root, world) is not None
    if world:
        live.update(id="b", slot="B", settings={"provider": "infinity", "dimensions": 4096})
    else:
        target["model"] = "large"
    assert de.latest(root, world) is None
    assert estimate() > small
