"""Infinity の復旧の確認 1 回分: 今の設定との照合と、失敗の分類。"""
import errno
import http.client
import socket
import ssl
import urllib.error

import pytest

from sherpa import embed_config, embed_infinity, embed_request, infinity, infinity_checks
from sherpa import infinity_recovery_probe as probe

C = {"provider": "infinity", "url": "http://infinity.test:7997", "model": "m", "dim": 512, "requested_dim": 512,
     "_recovery_job": "ingest:1", "batch": 7}


@pytest.fixture
def sent(monkeypatch):
    calls = []
    monkeypatch.setattr(infinity_checks, "fresh_settings", lambda **_limits: {})
    monkeypatch.setattr(embed_config, "cfg", lambda *_a, **_k: {**C, "batch": 50})
    monkeypatch.setattr(embed_infinity, "send", lambda texts, c, timeout: calls.append((texts, timeout)))
    return calls


def test_same_target_sends_one_fixed_short_text(sent):
    assert probe.check(C) == ("ok", None)
    assert sent == [([probe.PROBE_TEXT], 30)]


@pytest.mark.parametrize(("current", "reason"), [
    (None, "embedding_not_configured"),
    ({**C, "provider": "ollama"}, "target_changed"),
    ({**C, "url": "http://other.test:7997"}, "target_changed"),
    ({**C, "model": "other"}, "target_changed"),
    ({**C, "requested_dim": 256}, "dimension_changed"),
    ({**C, "dim": 256}, "dimension_changed")])
def test_a_changed_setting_stops_before_sending(sent, monkeypatch, current, reason):
    monkeypatch.setattr(embed_config, "cfg", lambda *_a, **_k: current)
    assert probe.check(C) == ("fatal", reason)
    assert sent == []


def test_unreadable_settings_stop_before_sending(sent, monkeypatch):
    monkeypatch.setattr(infinity_checks, "fresh_settings", lambda **_limits: None)
    assert probe.check(C) == ("fatal", "settings_unavailable")
    assert sent == []


def test_a_response_with_another_dimension_is_fatal_and_leaves_no_failure_note(sent, monkeypatch):
    def send(_texts, _c, _timeout):
        raise embed_infinity._send_error(infinity.InfinityError("dimension", "x"))
    monkeypatch.setattr(embed_infinity, "send", send)
    sink = []
    token = embed_request._failure_sink.set(sink)
    try:
        assert probe.check(C) == ("fatal", "response_dimension")
    finally:
        embed_request._failure_sink.reset(token)
    assert sink == []


@pytest.mark.parametrize("error", [embed_request.SendCancelled(), AssertionError()])
def test_a_stop_request_and_a_programming_error_are_not_taken_as_a_result(sent, monkeypatch, error):
    def send(_texts, _c, _timeout):
        raise error
    monkeypatch.setattr(embed_infinity, "send", send)
    with pytest.raises(type(error)):
        probe.check(C)


@pytest.mark.parametrize(("error", "recoverable"), [
    (ConnectionRefusedError(), True),
    (urllib.error.URLError(ConnectionResetError()), True),
    (urllib.error.URLError(socket.gaierror(8, "x")), True),
    (urllib.error.URLError(OSError(errno.EHOSTUNREACH, "x")), True),
    (http.client.IncompleteRead(b""), True),
    (urllib.error.URLError(ssl.SSLCertVerificationError()), False),
    (urllib.error.URLError(OSError(errno.ENOSPC, "x")), False),
    (urllib.error.URLError("unknown"), False),
    (http.client.InvalidURL(), False)])
def test_only_known_transport_failures_are_worth_waiting_for(error, recoverable):
    assert infinity._is_recoverable(error) is recoverable
    raised = embed_infinity._send_error(infinity.InfinityError("transport", "x", recoverable=recoverable))
    assert isinstance(raised, ConnectionError)
    assert (probe.transient_failure(raised) is not None) is recoverable
