"""登録の途中で実物の Infinity を止めて起動し直し、人の操作なしで続きから公開まで進むことを実アプリの経路で確かめる。

PG・ES・Neo4j・Infinity はどれも実物を使う。応答は作らず、`infinity.embed` は時間と結果を控えて素通しする。
Infinity を止める・起動するのは呼び出し側で、この試験はファイルで合図するだけ。

環境変数（両方あるときだけ動く）:
- SYNTH_INFINITY_PORT: `MODEL` を公開している試験用 Infinity の、127.0.0.1 のポート
- SYNTH_CONTROL: 合図に使う既存のディレクトリ。前回の合図が残っていれば始めない

合図の順:
1. 試験が `ready` を作る（初回の資料の送信が成功し、次の資料を送る直前）
2. 呼び出し側が Infinity を止めて `stopped` を作る
3. 試験が `waiting` を作る（実際の送信の失敗で復旧待ちに入った）
4. 呼び出し側が Infinity を起動し直す（合図は要らない）
終わりに、送信ごとの時間を `timing.json` へ書く（送った文は書かない）。
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import openpyxl
import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, embed_config, embed_request, infinity, infinity_recovery, llm, scope_sel, store, worlds
from sherpa.es import base, indices, missing_vectors, search
from sherpa.ingest import background
from sherpa.publication import binding, runtime, state

PORT = os.environ.get("SYNTH_INFINITY_PORT")
CONTROL = os.environ.get("SYNTH_CONTROL")
MODEL = "Qwen/Qwen3-Embedding-8B"
DIM = 256
ROWS_PER_VECTOR = 20
ROWS_PER_BOOK = 100
BATCH = 4
MARKER = re.compile(r"QX\d{5}")
# 実モデルの意味検索が資料を取り違えないよう、資料ごとに分野を離す。質問には品名の語を使わない
BOOKS = (
    ("garden", ("植木鉢", "腐葉土", "じょうろ", "球根", "剪定ばさみ"), "庭で花を育てるときに使うもの"),
    ("bicycle", ("ペダル", "チェーン", "サドル", "前輪スポーク", "変速機"), "二輪車を修理するための交換部品"),
    ("stationery", ("鉛筆", "消しゴム", "ノート", "万年筆", "付箋"), "机で字を書くための道具"),
    ("seafood", ("冷凍えび", "塩さば", "いくら", "ほたて貝柱", "干物あじ"), "海でとれた食べ物"),
)

READY_LIMIT = 600      # 登録の開始から、初回の資料の送信が成功して次を送る直前まで
STOPPED_LIMIT = 600    # `ready` から `stopped` まで
WAITING_LIMIT = 300    # `stopped` から復旧待ちに入るまで
RESUME_LIMIT = 2400    # `waiting` から取り込みの終わりまで。確認の間隔は 30 秒から倍に延び、最長 900 秒

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (PORT and CONTROL), reason="SYNTH_INFINITY_PORT と SYNTH_CONTROL を指定したときだけ動かす"),
]


def marker(book, row):
    return f"QX{book:02}{row:03}"


def book_groups(book):
    return [[marker(book, row) for row in range(start, start + ROWS_PER_VECTOR)]
            for start in range(0, ROWS_PER_BOOK, ROWS_PER_VECTOR)]


def expected_groups():
    return [group for book in range(len(BOOKS)) for group in book_groups(book)]


def write_books(root):
    for number, (name, items, _question) in enumerate(BOOKS):
        book = openpyxl.Workbook()
        book.active.append(["商品ID", "品名", "地域"])
        for row in range(ROWS_PER_BOOK):
            book.active.append([marker(number, row), f"{items[row % len(items)]}{row}", "東"])
        book.save(root / f"{name}.xlsx")
        book.close()


class RealInfinity:
    """実際の送信を素通しして時間と結果を控え、初回の資料の送信が成功した後、次の資料を送る直前で停止の合図を待つ。"""

    def __init__(self, control, send):
        self._send = send
        self._lock = threading.Lock()
        self._active = 0
        self._started = time.monotonic()
        self.control = control
        self.peak = 0          # 同時に走った送信の最大数
        self.gated = False
        self.problem = None
        self.attempts = []

    def embed(self, endpoint, model, texts, **options):
        if self.problem:
            raise AssertionError(self.problem)
        groups = [sorted(set(found)) for found in map(MARKER.findall, texts) if found]
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
            gate = bool(groups) and not self.gated and any(a["groups"] and a["error"] is None for a in self.attempts)
            self.gated = self.gated or gate
        try:
            if gate:
                self._wait_until_stopped()
            return self._measure(groups, endpoint, model, texts, options)
        finally:
            with self._lock:
                self._active -= 1

    def _wait_until_stopped(self):
        (self.control / "ready").touch(exist_ok=False)
        deadline = time.monotonic() + STOPPED_LIMIT
        while not (self.control / "stopped").exists():
            embed_request.check_send()
            if time.monotonic() >= deadline:
                self.problem = f"{STOPPED_LIMIT} 秒以内に stopped が作られませんでした"
                raise AssertionError(self.problem)
            time.sleep(0.5)

    def _measure(self, groups, endpoint, model, texts, options):
        attempt = {"groups": groups, "texts": len(texts), "dims": [], "error": None}
        started = time.monotonic()
        try:
            vectors = self._send(endpoint, model, texts, **options)
            attempt["dims"] = sorted({len(vector) for vector in vectors})
            return vectors
        except Exception as exc:
            attempt["error"] = exc.kind if isinstance(exc, infinity.InfinityError) else type(exc).__name__
            raise
        finally:
            attempt["started_s"] = round(started - self._started, 3)
            attempt["seconds"] = round(time.monotonic() - started, 3)
            with self._lock:
                self.attempts.append(attempt)

    def write_timing(self):
        rows = [{"document_texts": len(a["groups"]), **{k: a[k] for k in ("texts", "started_s", "seconds", "error")}}
                for a in self.attempts]
        sent = [a["seconds"] for a in self.attempts if a["groups"] and a["error"] is None]
        summary = {"model": MODEL, "dimensions": DIM, "peak_parallel": self.peak,
                   "document_requests": len(sent), "document_seconds": round(sum(sent), 3), "attempts": rows}
        (self.control / "timing.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture
def server(monkeypatch, tmp_path):
    port, control = int(PORT), Path(CONTROL)
    assert 0 < port < 65536
    assert control.is_dir(), "SYNTH_CONTROL は既存のディレクトリを指定してください"
    left = [name for name in ("ready", "stopped", "waiting", "timing.json") if (control / name).exists()]
    assert not left, f"前回の合図が残っています: {left}"

    host_port = f"127.0.0.1:{port}"
    url = f"http://{host_port}"
    system = {"ollama_allowlist": [host_port], "embed_provider": "ollama",
              "ai_registry": {url: {"name": "検索用", "kind": "infinity",
                                     "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
              "ai_assignments": {"embed": {"connection": url, "model": MODEL}},
              "infinity_embed_dim": DIM, "embed_table_max_rows": ROWS_PER_VECTOR, "embed_batch_size": BATCH,
              "embed_parallel": 1, "embed_request_timeout_s": 120, "search_embed_timeout_s": 60}
    urlopen = llm.urlopen_no_redirect

    def send_to_server_only(request, *args, **kwargs):
        target = request if isinstance(request, str) else request.full_url
        assert target.startswith(url + "/"), "試験用の Infinity 以外への送信を止めました"
        return urlopen(request, *args, **kwargs)

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(llm, "urlopen_no_redirect", send_to_server_only)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    assert MODEL in infinity.list_models(infinity.Endpoint(url), allowed_urls=[url])

    real = RealInfinity(control, infinity.embed)
    monkeypatch.setattr(infinity, "embed", real.embed)
    try:
        yield real
    finally:
        real.write_timing()


@pytest.fixture
def world(auth_disabled):
    name = "test_real_outage_" + uuid4().hex[:12]
    try:
        yield name
    finally:
        background.start_accepting()   # 時間切れで出した停止要求を後の試験へ残さない
        data = state.read(name)
        if data:
            for slot in (data["live"], data["standby"]):
                if slot and slot["slot"] == "B":
                    runtime.delete(name, slot)
        if store.get_world(name):
            worlds.delete(name)
        state.clear(name, unregistered=True)


def run_record(world, run_id):
    return next(run for run in store.list_ingest_runs(world) if run["id"] == run_id)


def wait_for(reached, server, finished, limit, what):
    deadline = time.monotonic() + limit
    while not reached():
        assert not finished.is_set(), server.problem or f"{what}より前に取り込みが終わりました"
        assert time.monotonic() < deadline, f"{what}まで {limit} 秒を超えました"
        time.sleep(0.5)


def supervise(server, world, run_id, finished):
    """段ごとの上限を見張り、復旧待ちに入ったら `waiting` を作る。待機中の状態を返す。"""
    waiting = {}

    def is_waiting():
        current = infinity_recovery.status(f"ingest:{run_id}")
        assert current.get("state") not in ("manual", "failed"), current
        if current.get("state") == "waiting":
            waiting.update(current)
        return bool(waiting)

    try:
        wait_for(lambda: server.gated, server, finished, READY_LIMIT, "初回の資料の送信の成功")
        # 上限で止めるのは送信側。ここは送信側が止まらないときの備えなので、少し長くする
        wait_for((server.control / "stopped").exists, server, finished, STOPPED_LIMIT + 30, "stopped の合図")
        wait_for(is_waiting, server, finished, WAITING_LIMIT, "復旧待ち")
        assert run_record(world, run_id)["status"] == "extracting"
        assert not (store.get_world(world) or {}).get("last_sig"), "待機中に公開されています"
        (server.control / "waiting").touch(exist_ok=False)
        assert finished.wait(RESUME_LIMIT), f"復旧待ちから取り込みの終わりまで {RESUME_LIMIT} 秒を超えました"
        return waiting
    except BaseException:
        # 止めないと、取り込みを実行している側が復旧を待ち続けて戻らない
        if not finished.is_set():
            background.request_stop()
        raise


def drain_through_outage(server, world, run_id):
    finished = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(supervise, server, world, run_id, finished)
        try:
            drained = drain_ingest_queue()
        finally:
            finished.set()
        return drained, watcher.result()


def check_sent_once(server):
    """実際に失敗し、20 行のまとまりがちょうど 1 回ずつ成功し、停止前に成功した分を送り直していないことを確かめる。"""
    documents = [a for a in server.attempts if a["groups"]]
    succeeded = [a for a in documents if a["error"] is None]
    first, outage = documents[:2]
    assert first["error"] is None
    assert outage["error"] in ("transport", "timeout", "http")
    assert len(succeeded) >= 3
    resent = [group for a in documents[1:] for group in a["groups"]]
    assert not [group for group in first["groups"] if group in resent]
    assert sorted(group for a in succeeded for group in a["groups"]) == expected_groups()
    assert all(a["dims"] == [DIM] for a in server.attempts if a["error"] is None)
    assert server.peak == 1


def check_recovered(waiting, run_id):
    recovered = infinity_recovery.status(f"ingest:{run_id}")
    assert recovered["state"] == "recovered"
    assert recovered["resumes"] > waiting["resumes"]
    assert recovered["total_checks"] >= waiting["total_checks"] >= 1


def check_published(world, run_id):
    assert run_record(world, run_id)["status"].startswith("auto_published")
    assert store.get_world(world)["last_sig"]
    live = state.read(world)["live"]
    assert live["settings"]["dimensions"] == DIM
    assert embed_config.effective_embed_table_max_rows(live["settings"]) == ROWS_PER_VECTOR
    with binding.select(world, live):
        assert indices._index_meta(world)["dim"] == DIM
    assert missing_vectors.count_missing_vectors(world) == 0
    hits = base._req("POST", f"/{base._index(world)}/_search",
                     {"size": 5000, "track_total_hits": True, "_source": ["text"]})["hits"]
    assert hits["total"]["value"] == len(hits["hits"])
    found = [name for hit in hits["hits"] for name in set(MARKER.findall(hit["_source"]["text"]))]
    assert sorted(found) == [marker(book, row) for book in range(len(BOOKS)) for row in range(ROWS_PER_BOOK)]


def check_search(world):
    for number, (name, _items, question) in enumerate(BOOKS):
        row = number * 25 + 7
        query = marker(number, row)
        hits, reason = search.search(world, query, scope_paths=scope_sel.ALL, vector=False)
        assert reason is None and hits, query
        assert f"{name}.xlsx" in hits[0]["doc_id"]
        cells = {int(value) for value in re.findall(r"\d+", hits[0]["locator"]["cell_range"])}
        assert cells == {row + 2}, query   # 1 行目は見出し

        hits, reason = search.search(world, question, scope_paths=scope_sel.ALL)
        assert reason is None and hits, question   # 理由があれば、意味検索を使わず全文検索だけになっている

        hits, reason = search.search_knn_only(world, question, scope_paths=scope_sel.ALL, k=1)
        assert reason is None and len(hits) == 1, question
        assert f"{name}.xlsx" in hits[0]["doc_id"], question
        assert sorted(set(MARKER.findall(hits[0]["text"]))) in book_groups(number), question
        assert len(hits[0]["row_group_chunk_ids"]) == ROWS_PER_VECTOR


def test_registration_resumes_after_real_infinity_restart(server, world, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    write_books(root)

    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    run_id = response.json()["run_id"]
    assert infinity_recovery.status(f"ingest:{run_id}") == {}

    drained, waiting = drain_through_outage(server, world, run_id)

    assert drained == 1
    check_recovered(waiting, run_id)
    check_sent_once(server)   # 質問の送信も控えに入るので、検索より先に確かめる
    check_published(world, run_id)
    # 公開版を選ばないと、公開版に保存された Infinity でなく現在の設定（Ollama）で照合される
    with binding.bind(world, state.read(world)["live"]):
        check_search(world)
