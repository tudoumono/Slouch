"""検索設定の「表をまとめて埋め込む最大行数」の保存と再読込。"""
from __future__ import annotations

from copy import deepcopy

from mock_api import SYSTEM_SETTINGS_VIEW, install_api_mocks

_OLLAMA = "http://localhost:11434"
_ROWS = "embed_table_max_rows"
_BATCH = "embed_batch_size"


def _open(page, web_base_url):
    settings = deepcopy(SYSTEM_SETTINGS_VIEW)
    config = {
        "revision": "r", "uses": [], "indices": [], "checks": {}, "image": {"ollama": True},
        "embed": [_OLLAMA, "current"],
        "cloud_endpoint": {"kind": "openai", "base_url": "https://api.example.invalid/v1"},
        "assignments": {"embed": None, "rerank": None}, "infinity_key_set": [],
        "connections": {_OLLAMA: {"name": "社内A", "models": [{"name": "current", "embed": True}]}},
    }
    writes = []

    def system(route):
        if route.request.method == "PUT":
            patch = route.request.post_data_json
            writes.append(patch)
            for key, value in patch.items():
                info = settings[key]
                info["configured"] = value
                info["effective"] = info["default"] if value is None else value
        route.fulfill(json=settings)

    install_api_mocks(page, system_settings=settings)
    page.route("**/admin/settings", system)
    page.route("**/admin/ai", lambda route: route.fulfill(json=config))
    page.goto(f"{web_base_url}/admin.html#vector-settings")
    return writes


def _expect_fields(page, *, rows, batch):
    """送信件数の既定も 50 のため、見出し・既定・現在・入力値を欄ごとに確かめて取り違えを防ぐ。"""
    from playwright.sync_api import expect

    page.locator('summary[aria-label="検索の詳細設定を表示"]').click()
    form = page.locator('.admin-ai[data-page="vector-settings"] form[data-action="tuning"]')
    for key, title, default, saved in (
            (_ROWS, "表をまとめて埋め込む最大行数", 20, rows), (_BATCH, "1回に送る件数", 50, batch)):
        field = form.locator(f'label:has(input[name="{key}"])')
        expect(field).to_be_visible()
        expect(field).to_contain_text(title)
        expect(field).to_contain_text(f"既定 {default} ・ 現在 {saved or default}")
        expect(field.locator("input")).to_have_value(str(saved or ""))
    return form


def _save(page, form, key, value):
    from playwright.sync_api import expect

    # 検索設定では状態欄の直後に動作確認の進捗欄が入るため、先頭の状態欄に限定する。
    status = page.locator('.admin-ai > [role="status"]').first
    form.locator(f'input[name="{key}"]').fill(str(value))
    expect(status).to_contain_text("まだ保存されていません")
    form.get_by_role("button", name="変更を保存").click()
    expect(status).to_have_text("保存しました。")


def test_table_max_rows_is_saved_and_kept_apart_from_batch_size(page, web_base_url):
    writes = _open(page, web_base_url)
    form = _expect_fields(page, rows=None, batch=None)
    _save(page, form, _ROWS, 50)
    assert writes == [{_ROWS: 50}]

    page.reload()
    form = _expect_fields(page, rows=50, batch=None)
    _save(page, form, _BATCH, 30)
    assert writes == [{_ROWS: 50}, {_BATCH: 30}]

    page.reload()
    _expect_fields(page, rows=50, batch=30)
