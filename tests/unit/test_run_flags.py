"""取り込みの記録の flags の解析（`run_flags`）と、渡した記録・確認できないときの `corpus_docs` の扱い。"""
from __future__ import annotations

import pytest

from sherpa import corpus_docs, run_flags, store

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("run", [
    None, {}, {"extraction_snapshot": None}, {"extraction_snapshot": ["x"]},
    {"extraction_snapshot": {}}, {"extraction_snapshot": {"flags": None}}, {"extraction_snapshot": {"flags": {"doc": "a"}}},
])
def test_missing_or_malformed_flags_are_empty(run):
    assert run_flags.flags_of(run) == []


def test_only_blocked_flags_with_doc_and_reason_are_kept():
    flags = [{"doc": "a.cbl", "reason": "read_failed", "action": "blocked"},
             {"doc": "b.cbl", "reason": "ambiguous", "action": "warn"},
             {"doc": None, "reason": "world_unresolved", "action": "blocked"},
             {"doc": "c.cbl", "reason": "", "action": "blocked"},
             {"doc": "d.cbl", "action": "blocked"}, "broken", None]
    assert run_flags.blocked_docs(flags) == {"a.cbl": "read_failed"}


def test_given_run_is_used_without_db_and_failed_read_stays_unknown(monkeypatch):
    def down(world, **kw):
        raise RuntimeError("db down")

    monkeypatch.setattr(store, "get_latest_run_summary", down)
    run = {"extraction_snapshot": {"flags": [{"doc": "a.cbl", "reason": "read_failed", "action": "blocked"}]}}

    assert corpus_docs.last_run_blocked_docs("w", run=run) == {"a.cbl": "read_failed"}
    assert corpus_docs.last_run_blocked_docs("w", run={}) == {}
    assert corpus_docs.last_run_blocked_docs("w") is None
