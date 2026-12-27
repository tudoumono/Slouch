"""空き不足で止まった取り込みに、別の障害が重なったときの再開を実 PG・ES・Neo4j で確かめる。

- 停止中に原本が変わり、変換の中間ファイルも欠けた・壊れたとき、再開が古い情報を公開せず、残りの変換結果は使い回す。
- 再開の途中で Infinity が止まっても、同じ run の中か、ワーカーの再起動の後に公開まで進む。
- OCR の反映の途中で空きが足りなくなったら保留にし、管理者の再開で送り直しなしに終える。

差し替えるのは ES の空きの値と Infinity の応答だけ。再開には通常の更新（refresh）を使う。
"""
import io
import json
import os
import threading
from collections import Counter
from email.message import Message
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import test_deferred_registration as registration
import test_initial_infinity_outage as outage_case
import test_unattended_infinity as unattended
import test_unattended_ocr as ocr_case
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, infinity_recovery, llm, worlds
from sherpa.es import embed_fill, embed_keep, indices, missing_vectors
from sherpa.ingest import ocr_followup
from sherpa.ingest import ocr_followup_outcome as outcome
from sherpa.ingest.derived import conv_cache
from sherpa.publication import binding, state

pytestmark = pytest.mark.slow

NOTE_COUNT = registration.NOTE_COUNT
FLUSH = 20   # 既定の 500 件では全文が 1 まとまりに収まり、途中まで保存した状態を作れない
ADDED_IN_OUTAGE = 2 * FLUSH   # 先読みで全部送り終えてから止まっても、再開で送る分が必ず 2 まとまり残る
find_notes = registration.NOTE_MARKER.findall

# 既存の fixture をこのファイルでも使う
base_world = outage_case.base_world
world = outage_case.world
server = outage_case.server
foreign = outage_case.foreign
fast_wait = outage_case.fast_wait
recovery_jobs = outage_case.recovery_jobs
conversions = registration.conversions
site = ocr_case.site


class Disk:
    """`short()` が真の間だけ、ES の空きを 1 バイトと答える。"""

    def __init__(self, monkeypatch):
        self.short = lambda: False
        self.refused = 0
        free = indices._es_free_bytes

        def free_bytes(*args, **kwargs):
            if not self.short():
                return free(*args, **kwargs)
            self.refused += 1
            return 1

        monkeypatch.setattr(indices, "_es_free_bytes", free_bytes)

    def recover(self):
        self.short = lambda: False


class Sends:
    """Infinity への要求を互換サーバーへ素通しし、受け付けられた資料の識別子を控える。`fail_after` の後は全部 503 にする。"""

    def __init__(self, monkeypatch):
        self.refused = 0
        self._accepted = []
        self._left = None
        self._lock = threading.Lock()
        self._urlopen = llm.urlopen_no_redirect
        monkeypatch.setattr(llm, "urlopen_no_redirect", self._send)

    def fail_after(self, body_requests):
        with self._lock:
            self._left = body_requests

    def recover(self):
        with self._lock:
            self._left = None

    def take(self):
        with self._lock:
            taken, self._accepted = self._accepted, []
        return taken

    def _send(self, request, *args, **kwargs):
        data = getattr(request, "data", None)
        notes = [note for text in json.loads(data)["input"] for note in find_notes(text)] if data else []
        with self._lock:
            if self._left == 0:
                self.refused += 1
                raise HTTPError(getattr(request, "full_url", str(request)), 503, "Service Unavailable",
                                Message(), io.BytesIO(b"{}"))
            if notes and self._left is not None:
                self._left -= 1
        response = self._urlopen(request, *args, **kwargs)
        with self._lock:
            self._accepted.extend(notes)
        return response


@pytest.fixture
def disk(monkeypatch):
    return Disk(monkeypatch)


@pytest.fixture
def sends(world, foreign, monkeypatch):   # 既存の fixture の差し替えより後に重ねる
    return Sends(monkeypatch)


def saved_vectors(world):
    return (embed_keep._counts(world) or (0,))[0]


@pytest.fixture
def stopped(server, world, conversions, disk, sends, monkeypatch, tmp_path):
    """初回登録が、埋め込みの一部だけを保存して空き不足で止まり、空きが戻った状態。"""
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", FLUSH)
    root = tmp_path / "notes"
    root.mkdir()
    notes = dict(registration.write_note(root, number) for number in range(NOTE_COUNT))
    server.recover()
    disk.short = lambda: saved_vectors(world) >= FLUSH
    run_id = outage_case.register(world, root)
    assert drain_ingest_queue() == 1
    disk.recover()

    assert disk.refused, "埋め込みの途中で空きを確かめる区切りに届きませんでした"
    assert not unattended.run_record(world, run_id)["status"].startswith("auto_published")
    assert indices._alias_targets(world) == [], "止まった登録の索引が公開されています"
    converted, prefetched = conversions
    before = set(converted)
    converted.clear()
    prefetched.clear()
    return SimpleNamespace(root=root, notes=notes, sent=set(sends.take()), converted=before)


def refresh(world):
    response = TestClient(api.app).post(f"/worlds/{world}/refresh")
    assert response.status_code in (200, 202), response.text
    return response.json()["run_id"]


def check_published(world, run_id, notes):
    """公開した索引と派生物に、`notes` の今の本文だけが過不足なく入っている。"""
    record = unattended.run_record(world, run_id)
    assert record["status"].startswith("auto_published"), (record["extraction_snapshot"] or {}).get("flags")
    expected = set(notes.values())
    with binding.select(world, state.read(world)["live"]):
        rows = ocr_case.indexed(world, "")
        found = Counter(note for row in rows for note in set(find_notes(json.dumps(row))))
        derived = {note for path in worlds.derived_rag_dir(world).rglob("*") if path.is_file()
                   for note in find_notes(path.read_text(encoding="utf-8", errors="ignore"))}
        lacking = missing_vectors.count_missing_vectors(world)
    problems = {"索引に無い": expected - found.keys(), "索引に残った古い本文": found.keys() - expected,
                "索引で重複": {note for note, count in found.items() if count > 1},
                "派生物に無い": expected - derived, "派生物に残った古い本文": derived - expected}
    assert {name: sorted(which) for name, which in problems.items() if which} == {}
    assert lacking == 0


# ---- 停止中の原本の変更と、中間ファイルの不足・破損 ----

def cache_slot(world, name):
    return conv_cache._conv_cache_slot(worlds.derived_dir(world) / conv_cache._CONV_CACHE_DIRNAME, name)


def replace(path, data):
    path.unlink()   # ハードリンクで中身を共有する派生物まで壊さない
    path.write_bytes(data)


def lose_files(world):
    """鍵の JSON が途中で切れた枠と、中身が 1 つ足りない枠を作る。"""
    unreadable, incomplete = "note-010.docx", "note-011.docx"
    replace(cache_slot(world, unreadable)[0], b"{")
    (cache_slot(world, incomplete)[1] / "rag" / f"{incomplete}.rag_chunks.jsonl").unlink()
    return {unreadable, incomplete}


def corrupt_files(world):
    """ファイルは揃っているが、断片が途中で切れた枠と、中身が全部 0 バイトの枠を作る。"""
    torn, emptied = "note-012.docx", "note-013.docx"
    chunks = cache_slot(world, torn)[1] / "rag" / f"{torn}.rag_chunks.jsonl"
    data = chunks.read_bytes()
    replace(chunks, data[:len(data) // 2])
    files = [path for path in cache_slot(world, emptied)[1].rglob("*") if path.is_file()]
    assert files
    for path in files:
        replace(path, b"")
    return {torn, emptied}


def edit_sources(root, notes):
    """変更 2 件（1 件は更新時刻を元に戻す）・追加 1 件・削除 1 件を行い、変換が要る資料名を返す。"""
    kept_time = root / "note-004.docx"
    before = kept_time.stat()
    edited = dict([registration.write_note(root, 3, "B"), registration.write_note(root, 4, "B"),
                   registration.write_note(root, NOTE_COUNT)])
    os.utime(kept_time, ns=(before.st_atime_ns, before.st_mtime_ns))
    notes.update(edited)
    (root / "note-007.docx").unlink()
    del notes["note-007.docx"]
    return set(edited)


@pytest.mark.parametrize("damage, must_reconvert", [(lose_files, True), (corrupt_files, False)],
                         ids=["lost", "corrupt"])
def test_resume_uses_current_sources_and_survives_damaged_cache(
        stopped, server, foreign, world, conversions, sends, damage, must_reconvert):
    """壊れ方によらず、公開した中身で判定する。変換し直したことまで求めるのは、不足を必ず検出できる壊れ方だけ。"""
    root, notes = stopped.root, stopped.notes
    edited = edit_sources(root, notes)
    damaged = damage(world)
    sources = ocr_case.fingerprints(root)

    run_id = refresh(world)
    assert drain_ingest_queue() == 1

    converted, prefetched = conversions
    assert edited | (damaged if must_reconvert else set()) <= set(converted)
    again = stopped.converted & {*converted, *prefetched}
    assert again <= edited | damaged, "変えていない資料を変換し直しています"
    sent = set(sends.take())
    assert sent <= set(notes.values()), "変更・削除した資料の古い本文を送っています"
    unchanged = stopped.sent & set(notes.values())
    assert unchanged - sent, "停止の前に保存した埋め込みを使い回していません"
    assert ocr_case.fingerprints(root) == sources
    check_published(world, run_id, notes)
    assert (foreign, server.unexpected) == ([], [])


# ---- 再開の途中の Infinity の停止と、ワーカーの再起動 ----

@pytest.mark.parametrize("restart", [False, True], ids=["recover_in_run", "restart_worker"])
def test_infinity_outage_while_resuming_from_low_disk(
        stopped, server, foreign, world, sends, fast_wait, recovery_jobs, monkeypatch, restart):
    _, queued = outage_case.restart_worker(monkeypatch, world)
    assert queued == [], "空き不足で止めた登録を、起動し直しただけで再開しています"

    notes = stopped.notes
    notes.update(registration.write_note(stopped.root, NOTE_COUNT + n) for n in range(ADDED_IN_OUTAGE))
    sends.fail_after(1)
    run_id = refresh(world)
    exposed, waited = [], []

    def in_outage():
        states = [infinity_recovery.status(job) for job in tuple(recovery_jobs.get(run_id, ()))]
        if waited or not any(found.get("consecutive", 0) >= 2 for found in states):
            return False
        waited.append(True)
        exposed.extend(indices._alias_targets(world))
        if not restart:
            sends.recover()
        return restart

    outage_case.drain_until(in_outage)
    assert waited and sends.refused, "再開の途中で復旧待ちに入りませんでした"
    assert exposed == [], "障害の間に、途中までの索引が公開されています"

    if restart:
        record = unattended.run_record(world, run_id)
        assert record["status"] == "failed" and record["extraction_snapshot"].get("interrupted") is True, record
        assert indices._alias_targets(world) == []
        sends.recover()
        candidates, queued = outage_case.restart_worker(monkeypatch, world)
        assert [found["run_id"] for found in candidates] == [run_id]
        assert queued == [("refresh", "queued")]
        assert drain_ingest_queue() == 1
        run_id = outage_case.run_rows(world)[-1]["id"]

    assert stopped.sent - set(sends.take()), "空き不足の前に保存した埋め込みを使い回していません"
    check_published(world, run_id, notes)
    assert (foreign, server.unexpected) == ([], [])


# ---- OCR の反映の途中の空き不足 ----

def index_rows(site):
    with site.published():
        return ocr_case.indexed(site.world, "")


def test_low_disk_while_adding_ocr_is_held_and_resumed(site, disk, monkeypatch):
    engine = ocr_case.SubstituteEngine()
    places = [ocr_case.SCAN_PLACE, ocr_case.PAGE_PLACE, ocr_case.SHEET_PLACE, *ocr_case.OTHER_PLACES]
    documents = {rel for _, rel, _ in places}
    originals = ocr_case.fingerprints(site.root)
    assert ocr_case.run_ocr(engine) > 0
    before = {(row["doc_id"], row["chunk_id"]) for row in index_rows(site)}
    assert before
    site.embedder.texts.clear()

    # 最初の文書の文字を送った後から足りなくする。その文書が反映まで進むかどうかは問わない
    disk.short = lambda: bool(site.embedder.sent_words())
    wait, started = ocr_case.follow_up(site.world)
    held = ocr_followup.summary(site.world)
    assert disk.refused
    assert (wait, started - held["done"]) == (ocr_followup.IDLE_SEC, outcome.HELD_STREAK), held
    assert (held["pending"], held["failed"]) == (len(documents) - held["done"], 0), held

    rows = index_rows(site)
    assert before <= {(row["doc_id"], row["chunk_id"]) for row in rows}, "公開中の本文が消えています"
    words = {word for word, _, _ in places if any(word in ocr_case.plain(row["text"]) for row in rows)}
    reflected = {rel for word, rel, _ in places if word in words}
    assert len(reflected) == held["done"], "保留にした文書の文字が索引に入っています"
    assert words == {word for word, rel, _ in places if rel in reflected}, "文書の一部だけが索引に入っています"

    # 空きが戻り、ワーカーが起動し直しても、管理者が再開するまで保留のまま
    disk.recover()
    monkeypatch.setattr(ocr_followup, "_rounds", ocr_followup._Rounds())
    assert ocr_case.follow_up(site.world) == (ocr_followup.IDLE_SEC, 0)
    assert ocr_followup.summary(site.world)["done"] == held["done"]

    assert ocr_followup.retry(site.world) == outcome.HELD_STREAK
    # 画像は読み直さず、残りの文書だけを反映する
    assert ocr_case.settle(site, engine, places) == (0, len(documents) - held["done"])
    texts = [text for text in site.embedder.texts if any(word in ocr_case.plain(text) for word in ocr_case.COLOURS)]
    assert len(texts) == len(set(texts)), "保留の前に送った文字を送り直しています"
    ocr_case.check_all_found(site, places)
    assert ocr_case.fingerprints(site.root) == originals
