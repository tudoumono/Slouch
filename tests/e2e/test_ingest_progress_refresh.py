"""資料フォルダの画面: 取り込みの件数が、画面を読み込み直さなくても進み、完了後の件数に変わることを確かめる。

`/status` は `loadInfinityStatus` も定期に読むため、応答は呼び出し回数でなく `state` の今の値で決める。
"""
from __future__ import annotations

import pytest
from mock_api import PREVIEW, WORLD, WORLD_STATUS_RESP, install_api_mocks
from playwright.sync_api import expect
from _ingest_ui import ACCEPTED, BUSY_ACTIONS, RUNNING_PROGRESS, _PREVIEW_URL, _fulfill, _pick_project_a, _route_json

STATUS_URL = "**/worlds/w1/status"
POLL_MS = 3500          # 通常の確認の間隔（3 秒）より少し長い
MAX_RETRY_MS = 61000    # 失敗後の取り直しの最長の間隔（60 秒）より少し長い
READ_TIMEOUT_MS = 15500       # 読み取りの締切（15 秒）より少し長い
PREVIEW_TIMEOUT_MS = 121000   # 下段の読み込みの締切（120 秒）より少し長い


def _running(done: int) -> dict:
    return {**WORLD_STATUS_RESP, "ingest_active": True, "actions": BUSY_ACTIONS,
            "running_progress": {**RUNNING_PROGRESS, "done": done, "total": 100}}


def _finished(run_id: int = 501) -> dict:
    counts = {"as_of": "2026-09-01T03:12:00+00:00", "scanned": 8, "indexed": 8, "office_failed": 0}
    return {**WORLD_STATUS_RESP, "scanned": 8, "indexed": 8, "counts_as_of": counts["as_of"],
            "last_completed_at": counts["as_of"], "last_completed_counts": counts, "last_run_id": run_id}


def _preview_with_added_document() -> dict:
    added = {**PREVIEW["documents"][0], "name": "4期/02_設計/01_基本設計/追加資料.md"}
    return {**PREVIEW, "documents": [*PREVIEW["documents"], added]}


def _start(page, web_base_url, status, **overrides) -> dict:
    """`state` を書き換えると次の応答から変わる。`hold` が真のあいだ、`/status` の応答は `held` に預かる。"""
    state = {"status": status, "status_code": 200, "worlds": [WORLD], "worlds_code": 200, "preview": PREVIEW,
             "hold": False, "held": [], **overrides}

    def handle_status(route):
        if state["hold"]:
            state["held"].append(route)
        elif state["status_code"] != 200:
            _fulfill(route, {"detail": "一時的な失敗"}, status=state["status_code"])
        else:
            _fulfill(route, state["status"])

    def handle_worlds(route):
        if route.request.method != "GET":
            route.fallback()
        elif state["worlds_code"] != 200:
            _fulfill(route, {"detail": "一時的な失敗"}, status=state["worlds_code"])
        else:
            _fulfill(route, {"worlds": state["worlds"]})

    install_api_mocks(page)
    page.route(STATUS_URL, handle_status)
    page.route("**/worlds", handle_worlds)
    page.route(_PREVIEW_URL, lambda route: _fulfill(route, state["preview"]))
    page.clock.install()
    page.goto(f"{web_base_url}/ingest.html")
    page.evaluate("window.__notReloaded = true")
    return state


def _progress(page):
    return page.locator('[data-stat="w1"] .active-run .ui-progress-count')


def _expect_progress(page, done: int) -> None:
    expect(_progress(page)).to_have_text(f"{done} / 100 件")


def _expect_finished(page) -> None:
    expect(page.locator('[data-stat="w1"]')).to_contain_text("検索できる資料 8 件")
    expect(page.locator('[data-stat="w1"] .active-run')).to_have_count(0)
    expect(page.locator("#count")).to_contain_text("使えます 5 ・")
    assert page.evaluate("window.__notReloaded") is True


def _finish(state) -> None:
    state["status"], state["preview"] = _finished(), _preview_with_added_document()


def _status_requests(page) -> list[str]:
    urls: list[str] = []
    page.on("request", lambda r: urls.append(r.url) if r.url.endswith("/worlds/w1/status") else None)
    return urls


def test_counts_advance_and_finish_without_reload(page, web_base_url):
    """件数が複数回変わり、完了すると上段・下段の両方の件数が新しくなる。"""
    state = _start(page, web_base_url, _running(10))
    _expect_progress(page, 10)
    expect(page.locator("#count")).to_contain_text("使えます 4 ・")
    for done in (40, 80):
        state["status"] = _running(done)
        page.clock.fast_forward(POLL_MS)
        _expect_progress(page, done)

    _finish(state)
    page.clock.fast_forward(POLL_MS)
    _expect_finished(page)


@pytest.mark.parametrize("target,message", [
    ("status_code", "状況を取得できません"),
    ("worlds_code", "登録情報を取得できません"),
])
def test_first_read_failure_recovers_and_follows(page, web_base_url, target, message):
    """最初の読み取りが失敗しても、自動の取り直しで復旧し、そのまま完了まで追う。"""
    state = _start(page, web_base_url, _running(10), **{target: 503})
    expect(page.locator("#list")).to_contain_text(message)

    state[target] = 200
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 10)
    expect(page.locator("#count")).to_contain_text("使えます 4 ・")

    _finish(state)
    page.clock.fast_forward(POLL_MS)
    _expect_finished(page)


def test_read_retries_are_finite_and_can_be_resumed_by_button(page, web_base_url):
    """失敗が続けば自動の取り直しは終わり、画面を開き直さずにボタンから再開できる。"""
    state = _start(page, web_base_url, _running(10), status_code=503)
    button = page.locator("#list [data-status-retry]")
    expect(page.locator('[data-stat="w1"]')).to_contain_text("状況を取得できません")
    expect(button).to_have_count(0)
    for _ in range(30):
        if button.count():
            break
        page.clock.fast_forward(MAX_RETRY_MS)
        page.wait_for_timeout(50)
    expect(button).to_be_visible()

    state["status_code"] = 200
    page.clock.fast_forward(MAX_RETRY_MS)
    page.wait_for_timeout(100)
    expect(button).to_be_visible()

    button.click()
    _expect_progress(page, 10)
    state["status"] = _running(40)
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 40)


@pytest.mark.parametrize("seen_running", [True, False], ids=["starts_late", "finishes_between_polls"])
def test_accepted_run_is_followed_even_if_status_lags(page, web_base_url, seen_running):
    """受付直後の状況にまだ取り込みが出ていなくても追い続ける。確認の合間に終わった場合も完了後の件数になる。"""
    state = _start(page, web_base_url, WORLD_STATUS_RESP)
    accepted = []

    def handle_refresh(route):
        accepted.append(route.request.method)
        _fulfill(route, {"ok": True, "world_id": "w1", "run_id": 501, "joined": False, "note": ACCEPTED}, status=202)

    page.route("**/worlds/w1/refresh**", handle_refresh)
    _route_json(page, "**/worlds/disk-estimate", {"state": "ready", "status": "ok", "lines": [], "files": 1})
    stat = page.locator('[data-stat="w1"]')
    expect(stat).to_contain_text("検索できる資料 3 件")
    page.on("dialog", lambda dialog: dialog.accept())
    page.locator('[data-refresh="w1"]').click()
    expect(page.locator("#listmsg")).to_contain_text(ACCEPTED)
    expect(stat).to_contain_text("検索できる資料 3 件")

    if seen_running:
        state["status"] = _running(10)
        page.clock.fast_forward(POLL_MS)
        _expect_progress(page, 10)
    _finish(state)
    page.clock.fast_forward(POLL_MS)
    _expect_finished(page)
    assert accepted == ["POST"]


@pytest.mark.parametrize("newer", ["void loadStat('w1')", "reloadAll()"], ids=["same_row", "row_replaced"])
def test_late_old_response_does_not_overwrite_newer_counts(page, web_base_url, newer):
    """先に始めた確認の応答が後から届いても、新しい件数を戻さず、追跡も止めない。"""
    state = _start(page, web_base_url, _running(10))
    _expect_progress(page, 10)
    state["hold"] = True
    page.evaluate("void loadStat('w1')")
    for _ in range(100):
        if state["held"]:
            break
        page.wait_for_timeout(20)
    assert state["held"]

    state["hold"], state["status"] = False, _running(40)
    page.evaluate(newer)
    _expect_progress(page, 40)
    for route in state["held"]:
        _fulfill(route, WORLD_STATUS_RESP)
    page.wait_for_timeout(200)
    _expect_progress(page, 40)

    state["status"] = _running(80)
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 80)


def test_repeated_reloads_keep_a_single_poll(page, web_base_url):
    """実行中に一覧を何度読み直しても、定期の確認は 1 本のまま。"""
    state = _start(page, web_base_url, _running(10))
    _expect_progress(page, 10)
    state["status"] = _running(40)
    page.evaluate("reloadAll(); reloadAll(); reloadAll()")
    _expect_progress(page, 40)
    page.wait_for_timeout(500)   # 読み直し 3 回分の下段の読み込みが終わってから数える

    requests = _status_requests(page)
    state["status"] = _running(80)
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 80)
    page.wait_for_timeout(200)
    assert len(requests) == 1


@pytest.mark.parametrize("code,shown", [(403, "#access-denied"), (404, "#regcard")])
def test_polling_stops_when_access_or_folder_is_gone(page, web_base_url, code, shown):
    """権限を失った・資料フォルダが消えたときは表示を切り替え、確認を続けない。"""
    state = _start(page, web_base_url, _running(10))
    _expect_progress(page, 10)
    state["status_code"] = code
    if code == 404:
        state["worlds"] = []
    page.clock.fast_forward(POLL_MS)
    expect(page.locator(shown)).to_be_visible()
    page.wait_for_timeout(200)

    requests = _status_requests(page)
    for _ in range(3):
        page.clock.fast_forward(MAX_RETRY_MS)
        page.wait_for_timeout(50)
    assert requests == []


def test_registration_tracking_survives_read_failure_without_resending(page, web_base_url):
    """登録の受付後に読み取りが失敗しても追跡を続け、登録そのものは送り直さない。"""
    state = _start(page, web_base_url, _running(10), worlds=[])
    posts = []

    def handle_register(route):
        if route.request.method != "POST":
            route.fallback()
            return
        posts.append(route.request.url)
        state["worlds_code"] = 503
        _fulfill(route, {"ok": True, "world_id": "w1", "run_id": 501, "joined": False, "note": ACCEPTED}, status=202)

    page.route("**/worlds", handle_register)
    _pick_project_a(page)
    page.locator("#regbtn").click()
    expect(page.locator("#listmsg")).to_contain_text("状況を確認できません")
    expect(page.locator("#list")).to_contain_text("取り込み中")

    state["worlds_code"], state["worlds"] = 200, [WORLD]
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 10)
    expect(page.locator("#listmsg")).to_be_empty()
    _finish(state)
    page.clock.fast_forward(POLL_MS)
    _expect_finished(page)
    assert len(posts) == 1


def _wait_until(page, ready) -> None:
    for _ in range(100):
        if ready():
            return
        page.wait_for_timeout(20)
    assert ready()


def _advance_until_shown(page, locator, step_ms: int) -> None:
    for _ in range(60):
        if locator.count():
            break
        page.clock.fast_forward(step_ms)
        page.wait_for_timeout(50)
    expect(locator).to_be_visible()


def _start_registration(page, web_base_url, **overrides) -> dict:
    """登録は受け付けられたが、資料フォルダがまだ一覧に現れない状態にする。`stalled` の読み取りには応答しない。"""
    state = _start(page, web_base_url, _running(10),
                   **{"worlds": [], "mark": None, "runs": [], "stalled": None, "reads": [], "posts": [], **overrides})

    def handle_worlds(route):
        if route.request.method == "POST":
            state["posts"].append(route.request.url)
            _fulfill(route, {"ok": True, "world_id": "w1", "run_id": 501, "joined": False, "note": ACCEPTED}, status=202)
        elif state["posts"] and state["stalled"] == "worlds":
            state["held"].append(route)
        else:
            route.fallback()

    def handle_runs(route):
        name = "mark" if "/runs/mark" in route.request.url else "runs"
        state["reads"].append(name)
        if state["stalled"] == name:
            state["held"].append(route)
        else:
            _fulfill(route, {"run": state["mark"]} if name == "mark" else {"world": "w1", "runs": state["runs"]})

    page.route("**/worlds", handle_worlds)
    page.route("**/ingest/runs**", handle_runs)
    _pick_project_a(page)
    page.locator("#regbtn").click()
    return state


@pytest.mark.parametrize("stalled", ["worlds", "mark", "runs"])
def test_registration_tracking_recovers_from_stalled_read(page, web_base_url, stalled):
    """追跡中の読み取りに応答が無くても締切で打ち切り、取り直して追跡を続ける。"""
    state = _start_registration(page, web_base_url, stalled=stalled, mark={"id": 501, "status": "auto_published"})
    _wait_until(page, lambda: state["held"])
    page.clock.fast_forward(READ_TIMEOUT_MS)
    expect(page.locator("#listmsg")).to_contain_text("応答がありません")

    state["stalled"], state["worlds"] = None, [WORLD]
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 10)
    expect(page.locator("#listmsg")).to_be_empty()
    assert len(state["posts"]) == 1


@pytest.mark.parametrize("mark", [None, {"id": 501, "status": "auto_published"}],
                         ids=["mark_missing", "finished_run_not_in_history"])
def test_unfindable_registration_stops_and_can_be_rechecked(page, web_base_url, mark):
    """受け付けた取り込みの記録が見つからなければ有限回で止まる。ボタンから再開でき、実行中と分かれば上限なく追う。"""
    state = _start_registration(page, web_base_url, mark=mark)
    button = page.locator("#list [data-track-run]")
    expect(page.locator("#listmsg")).to_contain_text("自動で確認し直します")
    _advance_until_shown(page, button, MAX_RETRY_MS)
    expect(page.locator("#regcard")).to_be_hidden()

    stopped_at = len(state["reads"])
    for _ in range(3):
        page.clock.fast_forward(MAX_RETRY_MS)
        page.wait_for_timeout(50)
    assert len(state["reads"]) == stopped_at

    state["mark"] = {"id": 501, "status": "extracting"}
    button.click()
    _wait_until(page, lambda: len(state["reads"]) > stopped_at)
    for _ in range(10):      # 失敗時の取り直しの上限（8 回）より多い
        page.wait_for_timeout(50)
        seen = len(state["reads"])
        page.clock.fast_forward(POLL_MS)
        _wait_until(page, lambda: len(state["reads"]) > seen)
    expect(button).to_have_count(0)

    page.wait_for_timeout(50)
    state["worlds"] = [WORLD]
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 10)
    assert len(state["posts"]) == 1


def test_missing_status_of_listed_folder_resyncs_only_once(page, web_base_url):
    """状況が 404 なのに一覧には残っている場合、同期し直しを繰り返さず、ボタンで復旧できる。"""
    state = _start(page, web_base_url, _running(10))
    _expect_progress(page, 10)
    reads: list[str] = []
    page.on("request", lambda r: reads.append(r.url) if r.method == "GET" and r.url.endswith("/worlds") else None)
    state["status_code"] = 404
    page.clock.fast_forward(POLL_MS)
    button = page.locator("#list [data-status-retry]")
    expect(button).to_be_visible()
    page.wait_for_timeout(200)

    settled = len(reads)
    assert settled >= 1
    for _ in range(3):
        page.clock.fast_forward(MAX_RETRY_MS)
        page.wait_for_timeout(50)
    assert len(reads) == settled
    expect(button).to_be_visible()

    state["status_code"] = 200
    button.click()
    _expect_progress(page, 10)


def test_accepted_run_that_never_appears_offers_recheck(page, web_base_url):
    """受け付けた取り込みが状況に現れないまま上限に達したら、ボタンを出す。押すと受付を送り直さずに追跡を再開する。"""
    state = _start(page, web_base_url, WORLD_STATUS_RESP)
    accepted = []

    def handle_refresh(route):
        accepted.append(route.request.method)
        _fulfill(route, {"ok": True, "world_id": "w1", "run_id": 501, "joined": False, "note": ACCEPTED}, status=202)

    page.route("**/worlds/w1/refresh**", handle_refresh)
    _route_json(page, "**/worlds/disk-estimate", {"state": "ready", "status": "ok", "lines": [], "files": 1})
    stat = page.locator('[data-stat="w1"]')
    expect(stat).to_contain_text("検索できる資料 3 件")
    page.on("dialog", lambda dialog: dialog.accept())
    page.locator('[data-refresh="w1"]').click()
    expect(page.locator("#listmsg")).to_contain_text(ACCEPTED)
    button = page.locator("#list [data-status-retry]")
    _advance_until_shown(page, button, POLL_MS)
    expect(stat).to_contain_text("受け付けた処理の状況を確認できません")

    button.click()
    expect(button).to_have_count(0)
    expect(stat).to_contain_text("検索できる資料 3 件")
    state["status"] = _running(10)
    page.clock.fast_forward(POLL_MS)
    _expect_progress(page, 10)
    assert accepted == ["POST"]


def test_stalled_preview_does_not_block_the_next_one(page, web_base_url):
    """下段の読み込みに応答が無くても締切で打ち切り、順番待ちの次の読み込みへ進む。"""
    _start(page, web_base_url, WORLD_STATUS_RESP)
    expect(page.locator("#count")).to_contain_text("使えます 4 ・")
    requests = []

    def handle_preview(route):
        requests.append(route)
        if len(requests) > 1:
            _fulfill(route, _preview_with_added_document())

    page.route(_PREVIEW_URL, handle_preview)
    page.evaluate("void loadPreviewInOrder(); void loadPreviewInOrder()")
    _wait_until(page, lambda: requests)
    page.wait_for_timeout(100)
    assert len(requests) == 1

    page.clock.fast_forward(PREVIEW_TIMEOUT_MS)
    expect(page.locator("#count")).to_contain_text("使えます 5 ・")
