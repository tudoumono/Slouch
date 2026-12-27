import shutil

import pytest
from _es_doc_fake import CONTENT_SIG, DocEs, chunk, patch_env
from test_es_doc_replace import _OLD, _replace_in_run, _untouched

from sherpa import es_publish
from sherpa.es import checkpoints, doc_replace
from sherpa.ingest import background
from sherpa.routers.ingest_messages import last_failure_message


@pytest.mark.parametrize("missing", ["free", "size"])
def test_run_stops_before_clone_and_resumes_without_embedding(monkeypatch, tmp_path, missing):
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [chunk("a.md", 3)])
    setattr(es, missing, None)
    assert doc_replace.ready("w", CONTENT_SIG) is None
    assert not any(path == "/_nodes/stats/fs" for _, path, _ in es.log)
    with pytest.raises(background.LowDiskStop) as stop:
        _replace_in_run(tmp_path)
    _untouched(es)
    assert not any("/_clone/" in path for _, path, _ in es.log)
    record = background.stop_record(stop.value)
    assert record["stop_reason"] == "low_disk"
    assert "確認でき" in last_failure_message("failed", [record["flags"][0]["reason"]], [])
    es.free, es.size = 50 << 30, 1 << 30
    monkeypatch.setattr(shutil, "disk_usage", lambda path: pytest.fail("unused cache"))
    assert _replace_in_run(tmp_path)["chunks"] == 1
    assert es.visible("a.md") == {"a.md#3"}


@pytest.mark.parametrize("missing", ["size", "free", "listing"])
def test_rebuild_unknown_stops_and_rechecks(monkeypatch, tmp_path, missing):
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [])
    if missing == "listing":
        es.fail.append(("GET", "/_cat/indices/", TimeoutError()))
    else:
        setattr(es, missing, None)
    with background.followup_scope():
        with pytest.raises(background.LowDiskStop):
            es_publish.rebuild_space_shortfall("w")
        _untouched(es)
        es.fail.clear()
        es.free, es.size = 50 << 30, 1 << 30
        assert es_publish.rebuild_space_shortfall("w") is None


@pytest.mark.parametrize("missing", ["es", "cache"])
def test_followup_checks_only_required_space(monkeypatch, tmp_path, missing):
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [])
    with monkeypatch.context() as failure:
        if missing == "es":
            es.free = None
        else:
            def unavailable(path):
                raise OSError("unavailable")
            failure.setattr(shutil, "disk_usage", unavailable)
        with background.followup_scope(), pytest.raises(background.LowDiskStop):
            checkpoints._space_point("w")
    es.free = 50 << 30
    with background.followup_scope():
        checkpoints._space_point("w")


def test_followup_does_not_trust_incomplete_node_stats(monkeypatch, tmp_path):
    from sherpa.es import base
    es = DocEs(docs=_OLD)
    patch_env(monkeypatch, tmp_path, es, [])

    def partial(*args, **kwargs):
        response = es.req(*args, **kwargs)
        response["_nodes"] = {"total": 2, "successful": 1, "failed": 1}
        return response

    with background.followup_scope():
        with monkeypatch.context() as failure:
            failure.setattr(base, "_req", partial)
            with pytest.raises(background.LowDiskStop):
                checkpoints._space_point("w")
        checkpoints._space_point("w")
