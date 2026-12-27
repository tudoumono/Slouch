"""`es.ocr_index_guard.check`: 公開版・原本・秘匿・除外・世代・OCR の公開の確かめ。"""
from __future__ import annotations

import hashlib
import os
from types import SimpleNamespace

import pytest

from sherpa import path_rules, worlds
from sherpa.es import ocr_index_guard as guard
from sherpa.ingest import derived_generation, ocr_text_sync
from sherpa.publication import binding, manifest, state
from sherpa.store import ocr_documents

WORLD = "w1"
REL = "scan.pdf"
RAW = b"%PDF-scan"


@pytest.fixture
def env(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    source = root / REL
    source.write_bytes(RAW)
    st = source.stat()
    digest = hashlib.sha256(RAW).hexdigest()
    record = {"id": "pub-1", "slot": "A", "status": "ready", "sig": "sig-1", "access": "access-1", "settings": {}}
    env = SimpleNamespace(
        source=source, record=record, latest={"live": dict(record), "busy": False}, access="access-1",
        files={REL: [st.st_mtime_ns, st.st_ctime_ns, st.st_size, digest]}, generation="gen-1",
        evidence="sha256:" + digest, rules=path_rules.EMPTY,
        document={"change_seq": 3, "published_seq": 3, "published_hash": "sha256:" + "b" * 64,
                  "source_content_hash": "sha256:" + digest, "engine_profile_hash": "sha256:" + "e" * 64})
    monkeypatch.setattr(binding, "current", lambda _world=None: env.record)
    monkeypatch.setattr(state, "read", lambda _world: env.latest)
    monkeypatch.setattr(state, "files", lambda _world, _slot: env.files)
    monkeypatch.setattr(manifest, "reading_conditions", lambda *_a: env.access)
    monkeypatch.setattr(worlds, "world_dir", lambda _world: root)
    monkeypatch.setattr(worlds, "derived_dir", lambda _world: root / "derived")
    monkeypatch.setattr(derived_generation, "active_generation_id", lambda _dir: env.generation)
    monkeypatch.setattr(ocr_text_sync, "current_content_hash", lambda *_a: env.evidence)
    monkeypatch.setattr(ocr_documents, "publication_state", lambda *_a: env.document)
    monkeypatch.setattr(path_rules, "rules_for", lambda _world: env.rules)
    return env


def _halt(rel=REL, **kw):
    with pytest.raises(guard.Halt) as caught:
        guard.check(WORLD, rel, **kw)
    return caught.value.state, caught.value.reason


def test_unchanged_document_passes_twice(env):
    snapshot = guard.check(WORLD, REL)
    assert guard.check(WORLD, REL, known=snapshot) == snapshot
    assert env.source.read_bytes() == RAW


@pytest.mark.parametrize("rel", ["", "/etc/passwd", "../x.pdf", "a//b.pdf", "a/./b.pdf"])
def test_unsafe_path_is_refused(env, rel):
    assert _halt(rel) == ("failed", "invalid_path")


def test_sensitive_name_is_refused(env):
    assert _halt("credentials.pdf") == ("stale", "sensitive")


def test_excluded_document_is_refused(env):
    env.rules = path_rules.Rules([path_rules.Rule(REL, path_rules.KIND_EXCLUDE)])
    assert _halt() == ("stale", "path_excluded")


def test_unreadable_exclusion_is_not_treated_as_none(env, monkeypatch):
    def unavailable(_world):
        raise path_rules.PathRulesUnavailable

    monkeypatch.setattr(path_rules, "rules_for", unavailable)
    assert _halt() == ("held", "path_rules_unavailable")


@pytest.mark.parametrize("record", [None, {"status": "building"}, {"sig": None}, {"access": None}])
def test_publication_must_be_bound(env, record):
    env.record = None if record is None else {**env.record, **record}
    assert _halt() == ("held", "publication_not_bound")


def test_switching_publication_is_held(env):
    env.latest["busy"] = True
    assert _halt() == ("held", "publication_busy")


def test_standby_or_replaced_publication_is_stale(env):
    env.latest["live"]["id"] = "pub-2"
    assert _halt() == ("stale", "publication_changed")


def test_changed_exclusion_settings_or_root_is_held(env):
    env.access = "access-2"
    assert _halt() == ("held", "source_conditions_changed")


@pytest.mark.parametrize("change", [{"published_seq": 2}, {"published_hash": None}])
def test_unpublished_ocr_is_held(env, change):
    env.document.update(change)
    assert _halt() == ("held", "ocr_not_published")


def test_missing_ocr_record_is_held(env):
    env.document = None
    assert _halt() == ("held", "ocr_not_published")


@pytest.mark.parametrize("evidence", [None, "sha256:" + "0" * 64])
def test_other_evidence_is_stale(env, evidence):
    env.evidence = evidence
    assert _halt() == ("stale", "source_changed")


def test_changed_source_is_stale(env):
    env.source.write_bytes(b"%PDF-new")
    assert _halt() == ("stale", "source_changed")


def test_deleted_source_is_stale(env):
    env.source.unlink()
    assert _halt() == ("stale", "source_missing")


def test_document_outside_publication_is_held(env):
    env.files = {}
    assert _halt() == ("held", "source_not_in_publication")


def test_recheck_finds_source_change(env):
    snapshot = guard.check(WORLD, REL)
    st = env.source.stat()
    os.utime(env.source, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert _halt(known=snapshot) == ("stale", "source_changed")


def test_recheck_finds_new_generation_and_new_ocr(env):
    snapshot = guard.check(WORLD, REL)
    env.generation = "gen-2"
    assert _halt(known=snapshot) == ("stale", "publication_changed")
    env.generation = "gen-1"
    env.document.update(change_seq=4, published_seq=4)
    assert _halt(known=snapshot) == ("stale", "publication_changed")
