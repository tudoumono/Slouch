"""容量不足で止まった初回登録を、実際の資料画面から条件を選んで再開し、索引の公開までを実 API と実 PG・ES・Neo4j で確かめる。

画面が受け取る `status` と `resume-plan` は、必ず実 API の応答を渡す。合成するのは、ログイン・ナビ・資料フォルダの一覧など周辺だけ。
`SYNTH_SCREEN_DIR` を指定すると、条件を選んだ時点の再開パネルだけを画像に残す。
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from _ingest_queue import drain_ingest_queue

from sherpa import store
from tests.e2e.conftest import web_base_url  # noqa: F401
from tests.integration.test_deferred_registration import conversions  # noqa: F401
from tests.integration.test_resume_plan import COUNTS, DIM, ROWS, URL, check_option, lab, show  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

E2E = Path(__file__).resolve().parents[1] / "e2e"
NEW_ROWS, NEW_DIM = 50, 128
CONDITION = f"行数 {NEW_ROWS}・次元 {NEW_DIM}"
WAIT_MS = 60_000   # 実 API の見積もりは、合成の応答と違い既定の 5 秒に収まるとは限らない


@contextmanager
def ingest_screen(lab, base_url):  # noqa: F811
    """資料画面を開き、`(page, 実 API へ渡した要求と応答)` を返す。画面の例外と外部への要求は、閉じた後に失敗にする。"""
    from mock_api import install_api_mocks

    relayed, outside, errors = [], [], []

    def relay(route):
        request, url = route.request, urlsplit(route.request.url)
        response = lab.client.request(request.method, url.path, params=url.query or None, content=request.post_data,
                                      headers={"content-type": "application/json"})
        relayed.append(SimpleNamespace(method=request.method, name=url.path.rsplit("/", 1)[1], status=response.status_code,
                                       payload=request.post_data_json if request.post_data else None,
                                       body=response.json()))
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def block(route):
        outside.append(route.request.url)
        route.abort()

    folders = {"worlds": [{"world_id": lab.world, "label": "合成の資料", "root_path": "/synthetic/docs"}],
               "registration_embedding": None}
    with sync_api.sync_playwright() as playwright, closing(playwright.chromium.launch()) as browser:
        page = browser.new_context(viewport={"width": 1366, "height": 900}, locale="ja-JP", timezone_id="Asia/Tokyo",
                                   service_workers="block").new_page()
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        # 後から登録した方が先に効くので、周辺の合成 → 実 API → 外部の遮断の順に重ねる
        install_api_mocks(page)
        page.route(re.compile(r"/worlds$"), lambda route: route.fulfill(json=folders))
        page.route(re.compile(rf"/worlds/{re.escape(lab.world)}/(status|resume-plan)(\?|$)"), relay)
        page.route(lambda url: not url.startswith(base_url + "/"), block)
        page.goto(f"{base_url}/ingest.html")
        yield page, relayed
    assert (errors, outside) == ([], [])


def save_panel(lab, box, token):  # noqa: F811
    target = os.environ.get("SYNTH_SCREEN_DIR")
    if not target:
        return
    text = box.inner_text()
    for private in (lab.world, str(lab.root), urlsplit(URL).hostname, token):
        assert private not in text, "再開パネルに、画像へ残せない値が出ている"
    box.screenshot(path=Path(target) / "resume-panel.png")


def start_on_screen(lab, base_url, saved):  # noqa: F811
    """画面で条件を選び、確認して再開する。`(画面が使った計画, 受け付けた run の ID)` を返す。"""
    with ingest_screen(lab, base_url) as (page, relayed):
        box, messages = page.locator("#resume-plan"), []
        row = box.locator("#resume-options tr").filter(has_text=CONDITION)
        start = box.get_by_role("button", name="この条件で再開")

        def accept(dialog):
            messages.append(dialog.message)
            dialog.accept()

        page.on("dialog", accept)
        expect(row).to_have_count(1, timeout=WAIT_MS)
        assert "status" in {call.name for call in relayed}
        shown = [call for call in relayed if call.name == "resume-plan"][-1]
        plan = shown.body
        assert (shown.method, shown.status, plan["eligible"]) == ("GET", 200, True)
        option = next(o for o in plan["options"] if (o["rows"], o["dim"]) == (NEW_ROWS, NEW_DIM))
        check_option(option, saved)
        for i, name in enumerate(COUNTS):
            count = option[name]
            expect(row.locator("td").nth(i)).to_have_text("未確認" if count is None else f"{count:,} 件")
        expect(row).to_contain_text("再開できます")
        expect(box.locator("#resume-facts dd").nth(3)).to_have_text(f"行数 {ROWS}・次元 {DIM}")

        row.get_by_role("button", name="選ぶ").click()
        expect(row.get_by_role("button", name="選択中")).to_be_visible()
        expect(box.get_by_label("両方変える")).to_be_checked()
        expect(box.locator("#resume-rows")).to_have_value(str(NEW_ROWS))
        expect(box.locator("#resume-dim")).to_have_value(str(NEW_DIM))
        expect(start).to_be_enabled()
        assert messages == [] and all(call.method == "GET" for call in relayed)
        save_panel(lab, box, plan["token"])

        start.click()
        expect(page.locator("#listmsg")).to_contain_text("受け付けました", timeout=WAIT_MS)
        expect(page.locator(f'[data-stat="{lab.world}"]')).to_contain_text("進行中の取り込み", timeout=WAIT_MS)
        expect(box).to_be_hidden()
        assert len(messages) == 1 and CONDITION in messages[0] and "料金" in messages[0]
        post, = [call for call in relayed if call.method == "POST"]
        assert (post.name, post.status) == ("resume-plan", 202)
        assert post.payload == {"rows": NEW_ROWS, "dim": NEW_DIM, "token": plan["token"], "confirm_cost": True}
        return plan, post.body["run_id"]


def check_finished_on_screen(lab, base_url):  # noqa: F811
    with ingest_screen(lab, base_url) as (page, _relayed):
        stat = page.locator(f'[data-stat="{lab.world}"]')
        finished = stat.locator(".status-section").filter(has_text="最後に成功した取り込み")
        expect(finished).to_be_visible(timeout=WAIT_MS)
        expect(finished).not_to_contain_text("まだありません")
        expect(stat).not_to_contain_text("進行中の取り込み")
        expect(page.locator("#resume-plan")).to_be_hidden()


@pytest.mark.slow
def test_resume_from_screen_publishes_chosen_rows_and_dim(lab, web_base_url, monkeypatch):  # noqa: F811
    monkeypatch.syspath_prepend(str(E2E))   # mock_api は、同じ場所の部品を名前だけで読み込む
    lab.register_until_low()
    cache, saved, before = lab.vectors(), lab.saved(), lab.run_ids()
    lab.disk.release()
    sent_before = len(lab.infinity.calls)

    # Playwright の同期 API は、動かしたスレッドにイベントループを残す。取り込みの処理へ影響させないよう分ける
    with ThreadPoolExecutor(max_workers=1) as screen:
        plan, run_id = screen.submit(start_on_screen, lab, web_base_url, saved).result()
        assert lab.run_ids() - before == {run_id}

        drained = drain_ingest_queue()
        record = next(r for r in store.list_ingest_runs(lab.world) if r["id"] == run_id)
        sent = lab.infinity.bodies(sent_before)
        show(lab.case, "resumed_from_screen", status=record["status"], drained=drained, inputs_sent=sum(sent.values()),
             flags=(record.get("extraction_snapshot") or {}).get("flags"))
        lab.check_resumed(SimpleNamespace(status=record["status"], sent=sent), plan, cache, saved, NEW_ROWS, NEW_DIM)
        lab.check_index(NEW_ROWS, NEW_DIM)
        assert lab.infinity.unexpected == []

        screen.submit(check_finished_on_screen, lab, web_base_url).result()
