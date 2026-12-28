"""管理画面の「処理状況の詳細確認」を開いたままでも、取り込みの結果が変わらず、件数が画面に追従することを実 PG・ES・Neo4j で確かめる。

取り込みの状態と公開状態の要約は実 API の応答を渡す。合成するのは、ログイン・フォルダの一覧・稼働状況・履歴など周辺だけ。
所要時間は比較のために表示し、合否には使わない（`-s` で読む）。
"""
import json
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, store
from sherpa.es import base, missing_vectors
from sherpa.publication import state
from tests.e2e.conftest import web_base_url  # noqa: F401
from tests.integration.test_deferred_registration import (  # noqa: F401
    NOTE_COUNT,
    NOTE_MARKER,
    conversions,
    deferred,
    write_note,
)

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

E2E = Path(__file__).resolve().parents[1] / "e2e"
WAIT_SEC = 60
WAIT_MS = WAIT_SEC * 1000
POLL_MS = 500            # 実際の画面は 30 秒ごと。短い取り込みにも重なるよう、時計を進めて間隔を詰める
HOLDS = 3                # 画面が追いつくまで取り込みを止める回数の上限
CORPUS_COUNT = NOTE_COUNT * 3   # 変換の件数は 100 件ごとに記録される。100 件では 0 と総数しか出ず、途中を確かめられない
COUNT, INDEXED, SCANNED = 3, 5, 6
UPDATED = re.compile(r"^最終更新 [\d:]+$")
COMPARED = ("scanned", "indexed", "office_failed", "graph_nodes", "graph_edges", "es_chunks", "es_state",
            "last_run_warnings", "last_run_blocked", "ingest_notices")


def count_text(progress):
    """進捗の記録から `(画面に出る件数, 0 より大きく総数未満か)` を作る。総数の無い記録は None。"""
    prefix = "step_" if progress.get("step_label") else ""
    done, total = progress.get(prefix + "done"), progress.get(prefix + "total")
    if not (isinstance(done, int) and isinstance(total, int) and total > 0 and 0 <= done <= total):
        return None
    return f"{done:,} / {total:,} 件（残り {total - done:,} 件）", 0 < done < total


class ProgressGate:
    """進捗の書き込みを素通しし、`armed` の間だけ、同じ件数が画面に出るまで取り込みを止める。"""

    def __init__(self, write):
        self.write = write
        self.serial = threading.Lock()   # 止めている間に別スレッドの記録で上書きされると、待つ件数が画面に出ない
        self.armed = False
        self.waiting = None
        self.held, self.followed = [], []
        self.released = threading.Event()

    def __call__(self, run_id, payload, *args, **kwargs):
        with self.serial:
            result = self.write(run_id, payload, *args, **kwargs)
            shown = count_text(payload or {})
            # 2 回目からは途中の件数だけを選ぶ（0 件と総数だけを見て追従とみなさない）
            if (self.armed and shown and len(self.held) < HOLDS and shown[0] not in self.held
                    and (not self.held or shown[1])):
                self.released.clear()
                self.held.append(shown[0])
                self.waiting = shown[0]
                # ここで例外にしても取り込み側が警告に変えるため、時間切れは held と followed の差で見つける
                self.released.wait(WAIT_SEC)
                self.waiting = None
            return result

    def seen(self, text):
        if text == self.waiting and text not in self.followed:
            self.followed.append(text)
            self.released.set()

    def close(self):
        self.armed = False
        self.released.set()


class JobsScreen:
    """`admin.html#jobs` を別スレッドで開き続け、取り込み中に自動更新を繰り返す。"""

    def __init__(self, world, base_url, gate):
        self.world, self.base_url, self.gate = world, base_url, gate
        self.client = TestClient(api.app)
        self.ready, self.done = threading.Event(), threading.Event()
        self.relayed, self.shown = [], []

    @contextmanager
    def opened(self):
        # Playwright の同期 API は、動かしたスレッドにイベントループを残す。取り込みの処理へ影響させないよう分ける
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._watch)
            try:
                assert self.ready.wait(WAIT_SEC), "管理画面を開けない"
                yield
            finally:
                self.done.set()
            future.result()

    def _watch(self):
        try:
            with self._page() as page:
                self._observe(page)
                self.ready.set()
                while not self.done.is_set():
                    self._refresh(page)
                    page.wait_for_timeout(POLL_MS)   # 他の待ち方では、待つ間の要求を中継できない
                self._check_finished(page)
        finally:
            self.ready.set()
            self.gate.close()

    @contextmanager
    def _page(self):
        from test_admin_console_ui import _install_console

        outside, errors = [], []

        def block(route):
            outside.append(route.request.url)
            route.abort()

        folders = {"worlds": [{"world_id": self.world, "label": "合成の資料"}]}
        with sync_api.sync_playwright() as playwright, closing(playwright.chromium.launch()) as browser:
            page = browser.new_context(viewport={"width": 1366, "height": 900}, locale="ja-JP",
                                       timezone_id="Asia/Tokyo", service_workers="block").new_page()
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            # 後から登録した方が先に効くので、周辺の合成 → 実 API → 外部の遮断の順に重ねる
            _install_console(page)
            page.route(re.compile(r"/worlds$"), lambda route: route.fulfill(json=folders))
            world = re.escape(self.world)
            page.route(re.compile(rf"/worlds/{world}/status$"), lambda route: self._relay(route, "status"))
            page.route(re.compile(rf"/admin/publication/{world}\?view=summary$"),
                       lambda route: self._relay(route, "summary"))
            page.route(lambda url: not url.startswith(self.base_url + "/"), block)
            page.clock.install()
            page.goto(f"{self.base_url}/admin.html#jobs")
            expect(page.locator("#tools time")).to_have_text(UPDATED, timeout=WAIT_MS)
            expect(page.locator("#screen > div").first.locator("th").nth(COUNT)).to_have_text("今の作業の件数")
            yield page
        assert (errors, outside) == ([], [])

    def _relay(self, route, name):
        url, started = urlsplit(route.request.url), time.perf_counter()
        response = self.client.get(url.path, params=url.query or None)
        self.relayed.append(SimpleNamespace(name=name, code=response.status_code, text=response.text,
                                            started=started, finished=time.perf_counter()))
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def _refresh(self, page):
        """画面自身の自動更新を 1 回起こし、公開状態の要約も同じ画面から取得する。表示した件数を返す。"""
        updated = page.locator("#tools time")
        before = updated.text_content()
        # 前の更新が終わってから進める。通信中に進めると、画面側の時間切れで要求が取り消される
        page.clock.fast_forward(31_000)
        expect(updated).not_to_have_text(before, timeout=WAIT_MS)
        expect(updated).to_have_text(UPDATED, timeout=WAIT_MS)
        page.evaluate("async url => { await (await fetch(url)).text(); }",
                      f"/admin/publication/{self.world}?view=summary")
        return self._observe(page)

    def _cells(self, page):
        return page.locator("#screen > div").first.locator("tbody tr").first.locator("td")

    def _observe(self, page):
        refused = [(call.name, call.code, call.text) for call in self.relayed if call.code != 200]
        assert not refused, "取り込み中の参照が拒否された"
        text, body = self._cells(page).nth(COUNT).text_content(), self.last_status()
        expected = count_text(body.get("running_progress") or {}) if body["ingest_active"] else None
        if expected:
            assert text == expected[0]
        if text not in self.shown[-1:]:
            self.shown.append(text)
        self.gate.seen(text)
        return text

    def last_status(self):
        return json.loads([call for call in self.relayed if call.name == "status"][-1].text)

    def _check_finished(self, page):
        # 状態の応答は数秒だけ使い回されるので、終わった直後は処理中のまま返ることがある
        deadline = time.monotonic() + WAIT_SEC
        while self._refresh(page) != "—":
            assert time.monotonic() < deadline, "取り込みの終了が画面に反映されない"
            page.wait_for_timeout(POLL_MS)
        body = self.last_status()
        for column, key in ((INDEXED, "indexed"), (SCANNED, "scanned")):
            expect(self._cells(page).nth(column)).to_have_text(str(body[key]) if body["counts_as_of"] else "未計測")


def settled_status(lab, run_id):
    deadline = time.monotonic() + WAIT_SEC
    while True:
        response = lab.client.get(f"/worlds/{lab.world}/status")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["last_run_id"] == run_id and not body["ingest_active"]:
            return body
        assert time.monotonic() < deadline, "取り込みの終了が状態に反映されない"
        time.sleep(0.2)


def check_outcome(lab, expected, record):
    """欠落・重複・警告・競合が無いことを確かめ、条件の間で比べる値を返す。"""
    snapshot = record.get("extraction_snapshot") or {}
    assert record["status"].startswith("auto_published"), snapshot.get("flags")
    assert sorted(lab.converted) == sorted(expected)
    assert set(lab.prefetched) <= set(expected)
    fixed = {*lab.probes, "dimension probe"}
    embedded = [sorted(set(NOTE_MARKER.findall(text))) for text in lab.sent if text not in fixed]
    assert sorted(embedded) == sorted([marker] for marker in expected.values())

    hits = base._req("POST", f"/{base._index(lab.world)}/_search", {"size": 500, "track_total_hits": True})["hits"]
    rows = [hit["_source"] for hit in hits["hits"]]
    assert hits["total"]["value"] == len(rows) == len({row["chunk_id"] for row in rows})
    indexed = [(re.search(r"note-\d{3}\.docx", row["doc_id"]).group(),
                sorted(set(NOTE_MARKER.findall(json.dumps(row, ensure_ascii=False))))) for row in rows]
    assert sorted(indexed) == sorted((name, [marker]) for name, marker in expected.items())
    missing = missing_vectors.count_missing_vectors(lab.world)

    final = settled_status(lab, record["id"])
    failed = (final["failed_files"] or {}).get("total", 0)
    assert (missing, failed, final["last_run_warnings"], final["last_run_blocked"], final["ingest_notices"]) == (
        0, 0, [], [], [])
    data = state.read(lab.world)
    assert (data["busy"], data.get("failure"), data["standby"], data["live"]["status"]) == (False, None, None, "ready")
    return {"status": record["status"], "converted": len(lab.converted), "embedded": len(embedded),
            "chunks": len(rows), "missing_vectors": missing, "failed": failed,
            "flags": sorted(json.dumps(flag, sort_keys=True, ensure_ascii=False) for flag in snapshot.get("flags") or []),
            **{key: final[key] for key in COMPARED}}


def ingest_round(lab, revision, screen=None):
    """全資料を同じ長さの別の版へ書き換えて取り込む。`seconds` はワーカーの処理だけの実時間。"""
    expected = dict(write_note(lab.root, number, revision) for number in range(CORPUS_COUNT))
    for record in (lab.sent, lab.converted, lab.prefetched):
        record.clear()
    known = {r["id"] for r in store.list_ingest_runs(lab.world)}
    with screen.opened() if screen else nullcontext():
        response = lab.client.post(f"/worlds/{lab.world}/refresh")
        assert response.status_code in (200, 202), response.text
        started = time.perf_counter()
        drained = drain_ingest_queue()
        finished = time.perf_counter()
    assert drained == 1
    record, = [r for r in store.list_ingest_runs(lab.world) if r["id"] not in known]
    assert record["id"] == response.json()["run_id"]
    if screen:
        assert screen.last_status()["last_run_id"] == record["id"]
    outcome = check_outcome(lab, expected, record)
    timings = (record.get("extraction_snapshot") or {}).get("stage_timings") or {}
    return SimpleNamespace(seconds=finished - started, started=started, finished=finished, outcome=outcome,
                           stages={name: timing.get("elapsed_ms") for name, timing in timings.items()})


def calls_during(screen, result):
    """ワーカーの処理中に始まって終わった、実 API への要求を種類ごとに返す。"""
    calls = {"status": [], "summary": []}
    for call in screen.relayed:
        if result.started <= call.started and call.finished <= result.finished:
            calls[call.name].append(round((call.finished - call.started) * 1000))
    return calls


def show(label, **values):
    print(f"[管理画面と取り込み] {label}: {json.dumps(values, ensure_ascii=False)}")


@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["normal_corpus_infinity"], indirect=True)
def test_open_jobs_screen_follows_ingest_without_changing_result(
        deferred, conversions, web_base_url, monkeypatch):  # noqa: F811
    monkeypatch.syspath_prepend(str(E2E))   # 画面の合成部品は、同じ場所の部品を名前だけで読み込む
    client, world, run, sent, probes, _, root, _ = deferred
    converted, prefetched = conversions
    gate = ProgressGate(store.update_ingest_run_progress)
    monkeypatch.setattr(store, "update_ingest_run_progress", gate)
    lab = SimpleNamespace(client=client, world=world, root=root, sent=sent, probes=probes,
                          converted=converted, prefetched=prefetched)

    # 全件の書き換えは大きな変更に当たりうるので、確認待ちにならない公開方法を選んでおく
    path = f"/admin/publication/{world}"
    response = client.post(path, json={"action": "mode", "mode": "auto", "token": client.get(path).json()["token"]})
    assert response.status_code == 200, response.text

    # 追加分は測る前に登録しておく。最初の回だけ「追加」が混ざると、条件の間で比べられない
    for number in range(NOTE_COUNT, CORPUS_COUNT):
        write_note(root, number)
    run(f"/worlds/{world}/refresh")

    # 実測。同じ内容の再取り込みは変換の控えが効くため、識別子の 1 文字だけを変える。「閉」で「開」を挟み、順序の偏りを減らす
    screen = JobsScreen(world, web_base_url, gate)
    closed_first = ingest_round(lab, "B")
    opened = ingest_round(lab, "C", screen)
    closed_last = ingest_round(lab, "D")
    calls = calls_during(screen, opened)
    closed_mean = statistics.mean([closed_first.seconds, closed_last.seconds])
    show("閉", seconds=[round(r.seconds, 3) for r in (closed_first, closed_last)],
         stages_ms=[closed_first.stages, closed_last.stages], outcome=closed_first.outcome)
    show("開", seconds=round(opened.seconds, 3), stages_ms=opened.stages, outcome=opened.outcome,
         calls_ms=calls, shown=screen.shown)
    show("差", seconds=round(opened.seconds - closed_mean, 3), ratio=round(opened.seconds / closed_mean, 3))
    assert closed_first.outcome == opened.outcome == closed_last.outcome
    assert calls["status"] and calls["summary"], "取り込み中の要求が無く、比較にならない"

    # 追従の確認。取り込みを止めて待つため、この回の時間は実測に含めない
    follower = JobsScreen(world, web_base_url, gate)
    gate.armed = True
    followed = ingest_round(lab, "E", follower)
    calls = calls_during(follower, followed)
    show("追従（同期あり・時間は対象外）", held=gate.held, shown=follower.shown,
         calls={name: len(times) for name, times in calls.items()})
    # 2 回目からは途中の件数でだけ止めるので、2 回以上なら 0 より大きく総数未満の表示を必ず含む
    assert len(gate.held) >= 2 and gate.followed == gate.held
    assert followed.outcome == closed_first.outcome
    assert calls["status"] and calls["summary"]
