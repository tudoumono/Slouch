import json
import shutil
import urllib.error

import pytest
from _es_doc_fake import DocEs, chunk, patch_env
from test_es_doc_replace import _OLD, _replace_in_run, _untouched

from sherpa import embeddings
from sherpa.es import base, bulk, checkpoints
from sherpa.ingest import background

GIB = 1 << 30


@pytest.mark.parametrize("first,second,expected", [
    (TimeoutError(), 50, 2),
    (503, 50, 2),
    (429, 50, 2),
    (TimeoutError(), 503, 2),
    (503, 9, 2),
    (403, 50, 1),
    (501, 50, 1),
    (9, 50, 1),
])
def test_only_read_free_space_again(monkeypatch, caplog, first, second, expected):
    requests = []

    def http(method, path, body, ndjson, timeout):
        requests.append((method, path))
        reply = (first, second)[len(requests) - 1]
        if isinstance(reply, Exception):
            raise reply
        if reply >= 400:
            raise urllib.error.HTTPError(path, reply, "synthetic", {}, None)
        return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": reply * GIB}}}}}

    monkeypatch.setattr(base, "_http", http)
    with background.followup_scope():
        if expected == 2 and second == 50:
            checkpoints._write_space_point("w", embedding=False)
        else:
            with pytest.raises(background.LowDiskStop) as stop:
                checkpoints._write_space_point("w", embedding=False)
            assert stop.value.free_bytes == (9 * GIB if 9 in (first, second) else None)
    assert requests == [("GET", "/_nodes/stats/fs")] * expected
    failures = [r for r in caplog.messages if "ES の空きの確認に失敗" in r]
    assert len(failures) == (0 if first == 9 else 2 if second == 503 else 1)


@pytest.mark.parametrize("skip", [True, False])
def test_replace_checks_cache_only_for_embed_targets(monkeypatch, tmp_path, skip):
    es = DocEs(docs=_OLD)
    es.indices[es.first]["meta"].update(embed_provider="p", embed_model="m", dim=3,
                                        embed_algo=embeddings.EMBEDDING_INPUT_ALGORITHM_ID, quant=embeddings.ES_VECTOR_QUANT)
    patch_env(monkeypatch, tmp_path, es, [chunk("a.md", 3, skip=skip)], ec={"provider": "p", "model": "m", "dim": 3})
    checked = []

    def unavailable(path):
        checked.append(path)
        raise OSError("unavailable")

    monkeypatch.setattr(shutil, "disk_usage", unavailable)
    if skip:
        assert _replace_in_run(tmp_path)["chunks"] == 1
        assert es.visible("a.md") == {"a.md#3"}
        assert not checked
    else:
        with pytest.raises(background.LowDiskStop):
            _replace_in_run(tmp_path)
        _untouched(es)
        assert len(checked) == 1


def test_skip_only_bulk_checks_es_without_cache(monkeypatch, tmp_path):
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [])
    monkeypatch.setattr(shutil, "disk_usage", lambda path: pytest.fail("unused cache"))
    sender = bulk._StreamingBulkSender("w", es.first)
    try:
        with background.followup_scope():
            args = sender, "w", ["a.md#3"], [{"text": "sample"}], ["sample"], [True], {"dim": 3}, True
            assert bulk._flush_doc_group(*args)
            es.free = 9 * GIB
            with pytest.raises(background.LowDiskStop):
                bulk._flush_doc_group(*args)
    finally:
        sender.close()


def test_read_retry_does_not_repeat_clone_or_writes(monkeypatch, tmp_path):
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [chunk("a.md", 3)])
    requests = []

    batches = []

    def http(method, path, *args, **kw):
        if "/_bulk" in path:
            batches.append(list(json.loads(args[0].splitlines()[0])))
        requests.append((method, path))
        if path == "/_nodes/stats/fs" and requests.count((method, path)) == 2:
            raise TimeoutError
        return es.req(method, path, *args, **kw)

    monkeypatch.setattr(base, "_req", http)
    assert _replace_in_run(tmp_path)["chunks"] == 1
    assert requests.count(("GET", "/_nodes/stats/fs")) == 3
    assert sum("/_clone/" in path for _, path in requests) == 1
    assert batches == [["index"], ["delete"]]
    assert sum(path == "/_aliases" for _, path in requests) == 1


def test_display_note_does_not_retry(monkeypatch):
    requests = []

    def http(method, path):
        requests.append((method, path))
        raise TimeoutError

    monkeypatch.setattr(base, "_req", http)
    with background.followup_scope():
        assert checkpoints._free_space_note("w")() == ""
    assert requests == [("GET", "/_nodes/stats/fs")]
