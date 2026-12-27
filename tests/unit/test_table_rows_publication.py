"""表の区切りは新規登録で選び、待機側でも引き継ぐ。"""
from unittest.mock import MagicMock

import pytest

from sherpa import embedding_choice, store, table_rows
from sherpa.publication import api, binding, state, updates


@pytest.mark.parametrize("provider", ["ollama", "openai", None])
def test_new_registration_pins_rows_without_changing_destination(monkeypatch, provider):
    system = {"embed_provider": "ollama"}
    if provider == "openai":
        system = {"cloud_provider": "openai", "openai_api_key": "sk-test"}
    if provider is None:
        monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    else:
        monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(store, "list_worlds_db", list)
    monkeypatch.setattr(store, "_read_system_settings_fresh", lambda: dict(system))
    connect = MagicMock()
    connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {
        "acquired": True, "ok": True, "state": None}
    monkeypatch.setattr(state, "_connect", connect)
    monkeypatch.setattr("sherpa.store.db._connect", connect)
    assert updates.register("sample", binding.current) is None
    system["embed_table_max_rows"] = 50
    live = updates.register("sample", binding.current)
    settings = live["settings"]
    assert settings["provider"] == provider and "key" not in settings
    system["embed_table_max_rows"] = 1
    with binding.select("sample", live), embedding_choice.selected("fill"):
        assert table_rows.for_world("sample") == 50


@pytest.mark.parametrize("saved, expected", [({}, 20), ({"embed_table_max_rows": 50}, 50)])
def test_build_keeps_live_rows_and_leaves_current_settings_untouched(saved, expected):
    data = {"live": state.new_slot("A", saved), "standby": None}
    current = {"model": "new", "embed_table_max_rows": 1}
    _, target = api._target(data, api.Command(action="build", token="test"), current)
    with binding.select("sample", target):
        assert table_rows.for_world("sample") == expected
    assert target["settings"]["model"] == "new"
    assert current == {"model": "new", "embed_table_max_rows": 1}
