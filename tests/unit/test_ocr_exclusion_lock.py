"""除外の設定があるときの公開データの照合が、自分のロックを待って止まらないこと。"""
from __future__ import annotations

import contextvars
import json
import sys
import threading
import traceback
import zipfile
from types import SimpleNamespace

import pytest

from sherpa import doc_ledger, path_rules, store, worlds
from sherpa.ingest import resolve_settings, source_scan
from sherpa.publication import binding, manifest, sources, state

WORLD = "v1"
TIMEOUT_S = 10
SECRET = "ocr/secret.pdf"
ARCHIVED = "bundle.zip/ocr/secret.pdf"
VISIBLE = "docs/visible.md"
CHANGED = "docs/changed.md"


def _start(fn):
    # 停止したスレッドが pytest の終了まで妨げないよう、終了時に join される ThreadPoolExecutor は使わない
    context, box = contextvars.copy_context(), {}

    def target():
        try:
            box["value"] = context.run(fn)
        except BaseException as exc:  # noqa: BLE001  呼び出し元のスレッドで送出し直す
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, box


def _result(started):
    thread, box = started
    thread.join(TIMEOUT_S)
    if thread.is_alive():
        frame = sys._current_frames().get(thread.ident)
        stack = "".join(traceback.format_stack(frame)) if frame else ""
        pytest.fail(f"{TIMEOUT_S} 秒以内に終わりません（デッドロックの疑い）\n{stack}")
    if "error" in box:
        raise box["error"]
    return box["value"]


class Case:
    def __init__(self, base):
        self.root = base / "source"
        self.derived = base / "derived" / WORLD
        self.archives = self.derived / "archives"
        self.unavailable = self.derived / ".unavailable" / "archives"
        self.rules = []
        self.record = None
        for path in (self.root / SECRET, self.root / VISIBLE, self.root / CHANGED, self.archives / ARCHIVED):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"original")
        with zipfile.ZipFile(self.root / "bundle.zip", "w") as archive:
            archive.writestr("ocr/secret.pdf", b"original")

    def publish(self, path, target_type):
        """種別を持たない旧い保存値で除外を設定し、その条件で公開済みの記録を作る。"""
        self.rules = [{"path": path, "kind": "exclude"}]
        # 公開済みの記録と照合できなくなる変更を見逃さないよう、製品の reading_conditions は使わずに組み立てる
        snapshot = json.dumps({WORLD: [{"path": path, "kind": "exclude", "outside_scope": False,
                                        "target_type": target_type}]}, ensure_ascii=False)
        st = self.root.stat()
        access = manifest.digest([str(self.root), st.st_dev, st.st_ino, {path_rules.ENV_KEY: snapshot}])
        parts = source_scan._scan_walk(self.root).parts
        self.record = {"id": "published", "slot": "A", "status": "ready", "access": access,
                       "sig": source_scan._sig(parts, resolve_settings.signature_of(WORLD))}
        return {name: list(stats) for name, *stats in parts}

    def reading(self, fn):
        with (worlds.pin_world_root(WORLD, self.root), binding.select(WORLD, self.record),
              sources.checking(WORLD)):
            return fn()

    def read(self, fn):
        return _result(_start(lambda: self.reading(fn)))


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    made = Case(base)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(base / "derived"))
    for name in ("SHERPA_MCP_WORLD", "SHERPA_MCP_WORLD_ROOT", "SHERPA_MCP_PUBLICATION", path_rules.ENV_KEY):
        monkeypatch.delenv(name, raising=False)
    # 種別の記憶が残っていると archives_dir を通らず、停止を再現できない
    monkeypatch.setattr(path_rules, "_TYPE_CACHE", {})
    monkeypatch.setattr(path_rules, "_last_good", None)
    monkeypatch.setattr(path_rules, "_fail_until", 0.0)
    monkeypatch.setattr(store, "get_system_settings",
                        lambda *a, **kw: {path_rules.SETTINGS_KEY: {WORLD: [dict(r) for r in made.rules]}})
    monkeypatch.setattr(doc_ledger, "ledger_rels", lambda *a, **kw: [])
    monkeypatch.setattr(resolve_settings, "signature_of", lambda *a, **kw: "resolve")
    monkeypatch.setattr(source_scan, "_sig",
                        lambda parts, resolve: manifest.digest([sorted(list(p) for p in parts), resolve]))
    monkeypatch.setattr(state, "files", lambda *a, **kw: {})
    return made


@pytest.mark.parametrize("path, target_type, hidden", [
    (SECRET, "file", SECRET),
    ("ocr", "folder", SECRET),
    (ARCHIVED, "file", ARCHIVED),
    ("bundle.zip/ocr", "folder", ARCHIVED),
])
def test_tool_finishes_and_hides_excluded_documents(case, path, target_type, hidden):
    case.publish(path, target_type)
    seen = []

    @path_rules.filtered_tool
    def run_tool(name, args, world):
        seen.append(worlds.archives_dir(world))
        hits = [{"doc_id": hidden}, {"doc_id": VISIBLE}]
        return {"hits": hits}, {hidden, VISIBLE}, list(hits), list(hits)

    result, docs, cites, cards = case.read(lambda: run_tool("search", {}, WORLD))

    assert seen == [case.archives]
    assert result["hits"] == cites == cards == [{"doc_id": VISIBLE}]
    assert docs == {VISIBLE}


@pytest.mark.parametrize("call, check", [
    (lambda: path_rules.rules_for(WORLD), lambda case, value: value.excluded(SECRET)),
    (lambda: sources.available(WORLD), lambda case, value: value is True),
    (lambda: worlds.archives_dir(WORLD), lambda case, value: value == case.archives),
    (lambda: sources.derived_roots(WORLD), lambda case, value: value[2] == case.archives),
], ids=["rules_for", "available", "archives_dir", "derived_roots"])
def test_any_first_call_finishes(case, call, check):
    case.publish(SECRET, "file")

    assert check(case, case.read(call))


def test_last_good_rules_finish_when_settings_are_unreadable(case, monkeypatch):
    case.publish(SECRET, "file")
    monkeypatch.setattr(path_rules, "_last_good", {WORLD: [path_rules.Rule(SECRET, "exclude")]})
    monkeypatch.setattr(store, "get_system_settings", _raise(ConnectionError("db")))

    rules, available = case.read(lambda: (path_rules.rules_for(WORLD), sources.available(WORLD)))

    assert rules.excluded(SECRET)
    assert available


def _raise(error):
    def fail(*args, **kwargs):
        raise error
    return fail


def test_never_loaded_rules_stay_closed(case, monkeypatch):
    case.publish(SECRET, "file")
    monkeypatch.setattr(store, "get_system_settings", _raise(ConnectionError("db")))

    def body():
        with pytest.raises(path_rules.PathRulesUnavailable):
            path_rules.rules_for(WORLD)
        return sources.available(WORLD), worlds.archives_dir(WORLD)

    assert case.read(body) == (False, case.unavailable)


@pytest.mark.parametrize("rules", [[], [{"path": "docs", "kind": "exclude"}]], ids=["removed", "replaced"])
def test_rules_changed_after_publication_stay_closed(case, rules):
    case.publish(SECRET, "file")
    case.rules = rules

    current, excluded, archives = case.read(
        lambda: (path_rules.rules_for(WORLD), sources.excluded(WORLD), worlds.archives_dir(WORLD)))

    assert current.excluded(VISIBLE) is bool(rules)
    assert excluded is None
    assert archives == case.unavailable


def test_changed_original_is_withheld(case, monkeypatch):
    previous = case.publish(ARCHIVED, "file")
    assert {VISIBLE, CHANGED} <= previous.keys()
    monkeypatch.setattr(state, "files", lambda *a, **kw: previous)
    (case.root / CHANGED).write_bytes(b"changed after publication")

    def body():
        return SimpleNamespace(
            rules=path_rules.rules_for(WORLD), excluded=sources.excluded(WORLD),
            archives=worlds.archives_dir(WORLD), roots=sources.derived_roots(WORLD),
            visible=sources.document_available(WORLD, VISIBLE),
            changed=sources.document_available(WORLD, CHANGED))

    got = case.read(body)

    assert got.excluded == {CHANGED}
    assert got.archives == case.unavailable
    assert got.roots is None
    assert got.visible and not got.changed
    assert got.rules.excluded(ARCHIVED)
    assert got.rules.derived_of_excluded(ARCHIVED + ".rag.md")


@pytest.mark.parametrize("scan", [
    lambda root: SimpleNamespace(walk=SimpleNamespace(complete=False, root=root), parts=[]),
    _raise(PermissionError("denied")),
], ids=["incomplete", "denied"])
def test_unreadable_originals_stay_closed(case, monkeypatch, scan):
    case.publish(SECRET, "file")
    monkeypatch.setattr(source_scan, "_scan_walk", scan)

    rules, excluded, archives = case.read(
        lambda: (path_rules.rules_for(WORLD), sources.excluded(WORLD), worlds.archives_dir(WORLD)))

    assert rules.excluded(SECRET)
    assert excluded is None
    assert archives == case.unavailable


@pytest.mark.parametrize("matches", [True, False])
def test_concurrent_readers_share_the_verified_result(case, monkeypatch, matches):
    case.publish(SECRET, "file")
    if not matches:
        (case.root / CHANGED).write_bytes(b"changed after publication")
    scan_walk = source_scan._scan_walk
    entered, release, calls = threading.Event(), threading.Event(), []

    def paused(root):
        calls.append(root)
        entered.set()
        assert release.wait(TIMEOUT_S * 2)
        return scan_walk(root)

    monkeypatch.setattr(source_scan, "_scan_walk", paused)

    def body():
        first = _start(lambda: sources.available(WORLD))
        try:
            if not entered.wait(TIMEOUT_S):
                _result(first)
                pytest.fail("原本の照合に到達しません")
            second = _start(lambda: worlds.archives_dir(WORLD))
            second[0].join(0.2)  # 照合の途中で読み取りが重なる状態を作る
        finally:
            release.set()
        return _result(first), _result(second)

    available, archives = case.reading(body)

    assert available is matches
    assert archives == (case.archives if matches else case.unavailable)
    assert len(calls) == 1
