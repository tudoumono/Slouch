"""埋め込みの保存方式を変える前後で、正常時の経過時間・要求と保存の件数・保存容量を比べる計測。
同じファイルを旧版・新版のそれぞれで流し、出力の行を並べて比べる。時間と容量は合否にしない。

    RESUME_SAVE_TIMING=1 pytest -s -m slow tests/unit/test_resume_save_timing.py

入口は索引の作り直しの Pass1（`build._embed_pass`）。偽物は外部境界（Infinity の 1 回の送信・ES・公開状態と計量の DB）だけ。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import sqlite3
import statistics
import threading
import time
import urllib.error
from array import array
from pathlib import Path

import pytest

from sherpa import embed_infinity, embed_request, embeddings, metering, worlds
from sherpa.es import base, build, embed_ahead, embed_cache, embed_fill, embed_keep
from sherpa.publication import state

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("RESUME_SAVE_TIMING") != "1", reason="RESUME_SAVE_TIMING=1 のときだけ計測する"),
]

W = "timing"
ROUNDS = 3
DOCS, CHUNKS_PER_DOC = 40, 50
TOTAL = DOCS * CHUNKS_PER_DOC
DIM, BATCH, PARALLEL = 1024, 50, 4
RESPONSE_SEC = 0.01   # 応答待ちの間に保存できる方式との差が出るように、送信ごとに一定の時間だけ待たせる


def _vector(seed: int) -> array:
    return array("f", array("b", random.Random(seed).randbytes(DIM)))


TEXTS = [f"架空の作業手順 {i:05d}。" + "受付の内容を確かめ、担当へ引き継ぐ。" * 8 for i in range(TOTAL)]


class _Infinity:
    """合成の応答。ベクトルは先に作っておき、計測に生成の時間を混ぜない。"""

    def __init__(self):
        self.vectors = {t: _vector(i) for i, t in enumerate([*TEXTS, *embed_keep.REF_TEXTS])}
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.requests, self.largest, self.body, self.peak_bytes = 0, 0, [], 0

    def send(self, texts, c, timeout):
        embed_request.check_send()
        size = _stored_bytes()
        with self._lock:
            self.requests += 1
            self.largest = max(self.largest, len(texts))
            self.body.extend(t for t in texts if t not in embed_keep.REF_TEXTS)
            self.peak_bytes = max(self.peak_bytes, size)
        time.sleep(RESPONSE_SEC)
        metering.acc_add(None)
        return [self.vectors[t] for t in texts]


class _Feed:
    def read(self, doc: dict):
        return ((f"{doc['name']}#{i}", {}, text, False) for i, text in enumerate(doc["texts"]))


def _stored_bytes() -> int:
    """キャッシュの置き場の全ファイル（WAL を含む）の大きさ。"""
    total = 0
    for path in worlds.semantic_dir(W).rglob("*"):
        try:
            total += path.stat().st_size
        except OSError:   # WAL は接続を閉じると消える
            pass
    return total


def _no_index(method, path, *args, **kwargs):
    body = json.dumps({"error": {"type": "index_not_found_exception"}, "status": 404}).encode()
    raise urllib.error.HTTPError(path, 404, "Not Found", {}, io.BytesIO(body))


def _code_id() -> str:
    """どちらの版を測ったかを出力で見分けるための、保存に関わるソースのハッシュ。"""
    digest = hashlib.sha256()
    for module in (build, embed_ahead, embed_cache, embed_fill, embeddings):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()[:12]


def _measure(server: _Infinity) -> tuple:
    """新しい実行として Pass1 を 1 回流す。戻りは `(実行の数え, 出力する計測値)`。"""
    server.reset()
    ec = {"provider": "infinity", "url": "http://infinity.invalid:7997", "model": "synthetic-embed",
          "dim": DIM, "batch": BATCH, "parallel": PARALLEL}
    docs = [{"name": f"d{n:02d}.md", "texts": TEXTS[n * CHUNKS_PER_DOC:(n + 1) * CHUNKS_PER_DOC]} for n in range(DOCS)]
    embed_fill.begin_run(W)
    run, guard = build._EmbedRun(ec), embed_fill._EmbedGuard(W)
    guard.isolated = run.isolated
    cpu, started = time.process_time(), time.perf_counter()
    error = build._embed_pass(W, docs, _Feed(), None, run, guard)
    wall_ms, cpu_ms = (time.perf_counter() - started) * 1000, (time.process_time() - cpu) * 1000
    stored = _stored_bytes()
    assert error is None and run.complete and not run.measure.get("destination_failed")
    return run, {
        "wall_ms": round(wall_ms, 1), "cpu_ms": round(cpu_ms, 1),
        "api_wait_ms": round(run.measure.get("api_wait_ms", 0.0), 1),
        "cache_lookup_ms": round(run.measure.get("cache_lookup_ms", 0.0), 1),
        "requests": server.requests, "body_sent": len(server.body), "embedded": run.embedded_total, "reused": run.reused_total,
        "stored_bytes": stored, "peak_bytes_seen": max(server.peak_bytes, stored)}


def _rows() -> dict:
    conn = sqlite3.connect(str(embed_cache._embed_cache_db_path(W)))
    try:
        return dict(conn.execute("SELECT key, vec FROM kv3").fetchall())
    finally:
        conn.close()


@pytest.fixture
def server(monkeypatch):
    s = _Infinity()
    monkeypatch.setattr(embed_infinity, "send", s.send)
    monkeypatch.setattr(base, "_http", _no_index)
    monkeypatch.setattr(state, "read", lambda world: None)
    monkeypatch.setattr(metering, "record", lambda *a, **k: None)
    return s


def test_time_requests_and_size_of_saving(server, monkeypatch, tmp_path):
    key_ec = {"provider": "infinity", "model": "synthetic-embed", "dim": DIM}
    expected = {embed_cache._chunk_key(key_ec, t): embeddings.quantize_vector(server.vectors[t]).tobytes() for t in TEXTS}
    assert len(expected) == TOTAL
    print("\n" + json.dumps({"code": _code_id(), "chunks": TOTAL, "dim": DIM, "batch": BATCH, "parallel": PARALLEL,
                             "response_ms": RESPONSE_SEC * 1000, "rounds": ROUNDS}))
    results: dict = {"fresh": [], "reuse": []}
    for n in range(ROUNDS):
        monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / f"round{n}"))   # 毎回、空のキャッシュから始める

        run, got = _measure(server)
        got["rows"] = len(rows := _rows())
        results["fresh"].append(got)
        print(json.dumps({"round": n + 1, "phase": "fresh", **got}))
        assert sorted(server.body) == sorted(TEXTS) and server.largest <= BATCH   # 本文は 1 件も重ねて送らない
        assert (run.embedded_total, run.reused_total) == (TOTAL, 0)
        assert rows == expected

        run, got = _measure(server)
        got["rows"] = len(rows := _rows())
        results["reuse"].append(got)
        print(json.dumps({"round": n + 1, "phase": "reuse", **got}))
        assert server.body == []   # 同じモデルかを確かめる決まった文のほかは送らない
        assert (run.embedded_total, run.reused_total) == (0, TOTAL)
        assert rows == expected

    for phase, rounds in results.items():
        print(json.dumps({"phase": phase, "median": {k: statistics.median(r[k] for r in rounds) for k in rounds[0]}}))
