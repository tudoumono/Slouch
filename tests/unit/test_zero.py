import pytest

from sherpa import disk_estimate as de
from sherpa.es import base, freshness, indices
from sherpa.publication import binding, state


@pytest.mark.parametrize("case", ["legacy", "unreadable", "ambiguous", "excluded"])
def test_fill_zero_requires_status_mapping(monkeypatch, case):
    live = {"id": "sample", "slot": "A", "status": "ready", "legacy_cache": True}
    monkeypatch.setattr(state, "read", lambda w: {"live": live})
    mapping = indices._mapping(16, "standard")["mappings"]
    if case == "legacy":
        mapping["properties"].pop("vector_status")
        mapping["properties"].pop("embedding")
        assert freshness.version_drift("w", {"source_excluded": True, "mapping_version": "10"}) == "mapping_version"
    alias = base.physical_index("w")
    calls = []

    def request(method, path, body=None, **kw):
        calls.append(path)
        if path == f"/{alias}/_count":
            assert body == {"query": {"term": {"vector_status": "missing"}}}
            return {"count": 0}
        assert path == f"/{alias}/_mapping" and method == "GET"
        if case == "unreadable":
            raise TimeoutError
        if case == "ambiguous":
            return {idx: {"mappings": mapping} for idx in ("a", "b")}
        return {"a": {"mappings": mapping}}

    monkeypatch.setattr(base, "_req", request)
    with binding.select("w", live):
        result = de.estimate_fill("w")
    print("SMOKE", case, result["status"], result.get("missing"), calls)
    if case == "excluded":
        assert result["status"] == "ok" and result["missing"] == result["need_bytes"] == 0
    else:
        assert result["status"] == "unknown" and "missing" not in result
