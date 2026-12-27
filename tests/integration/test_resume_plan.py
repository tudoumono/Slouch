"""初回登録が空き不足で止まった後、条件を比べて明示的に再開し、索引の公開までを実 API と実 PG・ES・Neo4j で確かめる。

模擬するのは Infinity の応答と ES の空きだけ。止まった時点で何が保存されたかは、件数を決め打ちせずキャッシュ DB から読む。
実測は `[resume-plan]` の行に出す（`-s` で見る）。
"""
import io
import json
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from uuid import uuid4

import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, disk_estimate, llm, store, table_rows, worlds
from sherpa.es import base, embed_cache, embed_fill, embed_keep, indices, missing_vectors
from sherpa.publication import binding, runtime, state
from tests.integration.test_deferred_registration import (  # noqa: F401
    conversions,
    write_note,
    write_parts_table,
)

URL = "https://resume88.invalid:7997"
MODEL = "sample"
ROWS, DIM = 20, 256
TABLE_ROWS = 100
HEADINGS = ("商品ID", "品名", "地域")   # `write_parts_table` が 1 行目に書く列見出し
FIXED_TEXTS = {*embed_keep.REF_TEXTS, "dimension probe"}   # 資料を含まない、モデルの照合と次元の測定の文
NOTES = range(1000, 2200)   # 識別子を全部 4 桁にそろえる
SAVE_EVERY = 500   # 製品の保存間隔（差し替えず、変わっていないことだけを確かめる）
COUNTS = ("inputs", "reused", "recompute")
SIZES = ("peak_bytes", "final_bytes", "free_bytes", "margin_bytes")
find_markers = re.compile(r"DELTA\d{4}A|X\d{3}(?!\d)").findall
find_headings = re.compile(r"領域見出し: 「([^」\n]*)」").findall   # 見出し行が領域の先頭行なので、生成側の表記は「領域見出し」


def show(case, step, **values):
    print(f"[resume-plan] {case} {step} "+ json.dumps(values, ensure_ascii=False, default=str), flush=True)


def input_id(text):
    """入力か断片 1 本を、含まれる文書・表の行の識別子の組で表す。識別子の無い表の見出しは列見出しの並び、どちらでもなければ空の組。"""
    return tuple(sorted(set(find_markers(text)))) or tuple(find_headings(text))


def expected_inputs(rows):
    """表を `rows` 行ずつ束ねたときに、埋め込みが要る入力の全部。表の見出しは行の束に入らず、単独の 1 本になる（`context_summary`）。"""
    table = [f"X{i:03}" for i in range(TABLE_ROWS)]
    groups = {tuple(table[s:s + rows]) for s in range(0, TABLE_ROWS, rows)}
    return {(f"DELTA{n}A",) for n in NOTES} | {HEADINGS} | groups


def cached_vectors(world):
    """キャッシュ DB にある `{キー: ベクトルのバイト列}`。まだ作られていなければ空。"""
    path = embed_cache._embed_cache_db_path(world)
    if not path.exists():
        return {}
    table = embed_cache._EMBED_CACHE_TABLES[embed_cache._embed_cache_kind(path)]
    with closing(sqlite3.connect(path, timeout=30)) as db:
        try:
            return dict(db.execute(f"SELECT key, vec FROM {table}").fetchall())
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            return {}


class Infinity:
    """接続先の代わり。受けた要求を控え、求められた次元のベクトルを返す。想定外の送信先と、資料とも決まった文とも照合できない入力は `unexpected` に残す。"""

    def __init__(self):
        self.calls, self.unexpected = [], []

    def send(self, request, timeout=None):
        if request.full_url != URL + "/embeddings":
            self.unexpected.append(request.full_url)
            raise AssertionError("想定外の送信先")
        body = json.loads(request.data)
        self.unexpected.extend(text for text in body["input"] if text not in FIXED_TEXTS and not input_id(text))
        size = body.get("dimensions") or DIM
        rows = [{"index": i, "embedding": [0.5] * size} for i in range(len(body["input"]))]
        response = io.BytesIO(json.dumps({"model": MODEL, "data": rows}).encode())
        self.calls.append({"texts": list(body["input"]), "dim": size})
        return response

    def bodies(self, start=0):
        """`start` 番目以降の要求で受けた本文の `{(入力, 次元): 回数}`。"""
        return Counter((found, call["dim"]) for call in self.calls[start:]
                       for text in call["texts"] if (found := input_id(text)))


class Disk:
    """ES の空き。`arm` の後は、一部だけが保存され未送信も残る時点から 1 バイトと答える。"""

    def __init__(self, world, infinity, real_free, real_filesystems):
        self.world, self.infinity = world, infinity
        self.real_free, self.real_filesystems = real_free, real_filesystems
        self.low, self.limit, self.start, self.before, self.at_stop = False, None, 0, 0, None

    def arm(self, limit, *, before=0):
        self.limit, self.before, self.start = limit, before, len(self.infinity.calls)

    def release(self):
        self.low, self.limit = False, None

    def free(self, *args, **kwargs):
        if self.limit is not None and not self.low:
            saved = len(cached_vectors(self.world)) - self.before
            answered = len(self.infinity.bodies(self.start))
            if saved >= SAVE_EVERY and answered < self.limit:
                self.low, self.at_stop = True, {"cached": saved, "answered": answered}
        return 1 if self.low else self.real_free(*args, **kwargs)

    def filesystems(self):
        """見積もりが見る `(ES, Neo4j)` の置き場。止まっている間だけ ES の空きを `free` とそろえ、置き場の同一性と総量は実物のまま返す。"""
        es, neo = self.real_filesystems()
        return (replace(es, free=1) if self.low else es), neo


class Lab:
    """1 つの資料フォルダを、管理画面と同じ API とキューの処理だけで動かす。"""

    def __init__(self, case, world, root, infinity, disk, inputs, processed):
        self.case, self.world, self.root, self.infinity, self.disk = case, world, root, infinity, disk
        self.inputs = inputs   # {キャッシュのキー: (入力, 次元)}
        self.converted, self.prefetched = processed
        self.client = TestClient(api.app)
        self.path = f"/worlds/{world}/resume-plan"

    def live(self):
        return state.read(self.world)["live"]

    def vectors(self):
        with binding.select(self.world, self.live()):
            return cached_vectors(self.world)

    def saved(self):
        """キャッシュ DB に永続化されている本文の `{(入力, 次元)}`。"""
        return {self.inputs[key] for key in self.vectors() if key in self.inputs}

    def run_ids(self):
        return {record["id"] for record in store.list_ingest_runs(self.world)}

    def run(self, stage, path, payload=None, accepted=None):
        """受付からキューの処理まで通し、実測を出して返す。`accepted` は受付の直後、処理の前に呼ぶ。"""
        self.converted.clear()
        self.prefetched.clear()
        start, started = len(self.infinity.calls), time.monotonic()
        response = self.client.post(path, json=payload)
        assert response.status_code in (200, 202), f"{stage}: {response.status_code} {response.text}"
        if accepted is not None:
            accepted(response)
        drained = drain_ingest_queue()
        seconds = round(time.monotonic() - started, 2)
        record = next(r for r in store.list_ingest_runs(self.world) if r["id"] == response.json()["run_id"])
        sent = self.infinity.bodies(start)
        settings = self.live().get("settings") or {}
        show(self.case, stage, status=record["status"], flags=(record.get("extraction_snapshot") or {}).get("flags"),
             drained=drained, seconds=seconds, converted=len(self.converted), prefetched=len(self.prefetched),
             requests=len(self.infinity.calls) - start, inputs_sent=sum(sent.values()), distinct_sent=len(sent),
             dims_sent=dict(Counter(dim for _found, dim in sent.elements())), cached=len(self.vectors()),
             settings={"rows": settings.get("embed_table_max_rows"), "dim": settings.get("dimensions")},
             effective_rows=table_rows.for_world(self.world))
        return SimpleNamespace(status=record["status"], sent=sent, converted=set(self.converted))

    def register_until_low(self):
        self.disk.arm(len(expected_inputs(ROWS)))
        result = self.run("stopped", "/worlds", {"path": str(self.root), "world_id": self.world})
        self.check_stopped(result)
        assert self.saved() <= set(result.sent), "接続先が答えていない入力がキャッシュにある"
        return result

    def check_stopped(self, result):
        show(self.case, "injection", at_stop=self.disk.at_stop, saved_after_stop=len(self.saved()),
             answered=len(result.sent), answered_but_unsaved=len(set(result.sent) - self.saved()))
        assert self.disk.low, "一部だけを保存し未送信も残る状態で、空きを確かめる区切りに届かなかった"
        assert not result.status.startswith("auto_published")
        assert not self.live().get("published_at")

    def plan(self, **params):
        response = self.client.get(self.path, params=params)
        assert response.status_code == 200, response.text
        return response.json()

    def compare(self, rows, dim):
        """空きが無い間と戻した後に条件を比べ、比べるだけでは何も変わらないことを確かめて、後の方を返す。"""
        def snapshot():
            return self.vectors(), len(self.infinity.calls), self.run_ids(), self.live()["settings"]

        before, saved = snapshot(), self.saved()
        blocked = self.plan(rows=rows, dim=dim)
        assert self.disk.low and blocked["options"]
        assert not any(option["allowed"] for option in blocked["options"]), "空きが無いのに再開を許した"
        self.disk.release()
        started = time.monotonic()
        plan = self.plan(rows=rows, dim=dim)
        show(self.case, "plan", seconds=round(time.monotonic() - started, 2),
             **{key: value for key, value in plan.items() if key != "token"})
        assert snapshot() == before, "比較だけで、キャッシュ・送信・取り込み・設定のどれかが変わった"
        assert plan["eligible"] is True, plan["reason"]
        assert plan["token"]
        for name in ("processed", "remaining"):   # 保存済みも未送信もあるので、0 は未確認の取り違え
            assert plan[name] is None or plan[name] > 0, name
        wanted = {*product((20, 50), (256, 128)), (plan["rows"], plan["dim"]), (rows, dim)}
        assert {(option["rows"], option["dim"]) for option in plan["options"]} == wanted
        for option in plan["options"]:
            check_option(option, saved)
        return plan

    def request(self, token, rows, dim, *, confirm=True):
        return {"rows": rows, "dim": dim, "token": token, "confirm_cost": confirm}

    def reject(self, reason, payload):
        """再開が断られ、取り込みも送信も始まらないことを確かめる。"""
        before = self.run_ids(), len(self.infinity.calls)
        response = self.client.post(self.path, json=payload)
        show(self.case, "rejected", reason=reason, http=response.status_code)
        assert 400 <= response.status_code < 500, f"{reason}: {response.status_code} {response.text}"
        assert (self.run_ids(), len(self.infinity.calls)) == before, reason

    def resume(self, stage, token, rows, dim):
        """明示的に再開する。処理が始まる前に同じ要求を重ねても、取り込みは 1 つしか増えない。"""
        payload, before = self.request(token, rows, dim), self.run_ids()

        def twice(response):
            assert response.status_code == 202, response.text
            again = self.client.post(self.path, json=payload)
            show(self.case, "twice", http=again.status_code)
            assert again.status_code < 500, again.text
            assert self.run_ids() - before == {response.json()["run_id"]}, "二重の要求で取り込みが増えた"

        return self.run(stage, self.path, payload, accepted=twice)

    def check_resumed(self, result, plan, cache, saved, rows, dim):
        """再開で送ったのが、止まった時点の DB に無かった入力だけで、保存済みの分はそのまま使われたことを確かめる。"""
        wanted = {(found, dim) for found in expected_inputs(rows)}
        lacking = wanted - saved
        option = next(o for o in plan["options"] if (o["rows"], o["dim"]) == (rows, dim))
        show(self.case, "resent", wanted=len(wanted), saved_at_stop=len(saved), reusable=len(wanted & saved),
             sent=len(result.sent), resent_saved=len(set(result.sent) & saved),
             unsent_lacking=len(lacking - set(result.sent)), estimate={name: option[name] for name in COUNTS})
        assert result.status.startswith("auto_published")
        assert set(result.sent) == lacking, "送った入力が、停止時点の DB に無かった分と一致しない"
        assert [found for found, count in result.sent.items() if count > 1] == [], "同じ入力を 2 回送った"
        after = self.vectors()
        used = {key: vector for key, vector in after.items() if self.inputs.get(key) in wanted}
        assert {self.inputs[key] for key in used} == wanted
        assert all(cache[key] == vector for key, vector in used.items() if key in cache), "保存済みのベクトルが変わった"
        with binding.select(self.world, self.live()):
            kind = embed_cache._embed_cache_kind(embed_cache._embed_cache_db_path(self.world))
        assert kind == "i8" and {len(vector) for vector in used.values()} == {dim}

    def check_index(self, rows, dim):
        """公開中の索引に、欠け・重複・次元や束の違い・出典のずれが無いことを確かめる。"""
        live = self.live()
        with binding.select(self.world, live):
            index, = indices._alias_targets(self.world)
            index_dim = indices._index_meta(self.world)["dim"]
            lacking = missing_vectors.count_missing_vectors(self.world)
            found = base._req("POST", f"/{base._index(self.world)}/_search", {
                "size": 2000, "track_total_hits": True,
                "_source": ["doc_id", "chunk_id", "text", "locator", "row_group", "row_group_head_chunk_id"]})["hits"]
            vectors = base._req("POST", f"/{base._index(self.world)}/_count",
                                {"query": {"exists": {"field": "embedding"}}})["count"]
        chunks = [hit["_source"] for hit in found["hits"]]
        assert found["total"]["value"] == len(chunks)
        seen = Counter(marker for chunk in chunks for marker in set(input_id(chunk["text"])))
        expected = {marker for found_id in expected_inputs(rows) for marker in found_id}
        missing, surplus = sorted(expected - seen.keys()), sorted(seen.keys() - expected)
        unidentified = [chunk["chunk_id"] for chunk in chunks if not input_id(chunk["text"])]
        duplicated = sorted(marker for marker, count in seen.items() if count > 1)
        groups = Counter(len(chunk["row_group"]["chunk_ids"]) for chunk in chunks if chunk.get("row_group"))
        show(self.case, "index", index=index, chunks=len(chunks), vectors=vectors, missing_vectors=lacking,
             missing=missing[:10], duplicated=duplicated[:10], surplus=surplus[:10], unidentified=unidentified[:10],
             dim=index_dim, row_group_sizes=dict(groups))
        assert (missing, duplicated, surplus, unidentified, lacking) == ([], [], [], [], 0)
        assert live["status"] == "ready" and live["published_at"]
        assert (live["settings"]["embed_table_max_rows"], live["settings"]["dimensions"]) == (rows, dim)
        assert index_dim == dim
        assert vectors == len(expected_inputs(rows))
        check_sources({marker: chunk for chunk in chunks for marker in input_id(chunk["text"])}, rows)

    def check_closed(self, token, rows, dim):
        """公開した後は再開できず、通常の更新は選んだ条件のまま、送り直さずに続けられることを確かめる。"""
        plan = self.plan()
        show(self.case, "closed", eligible=plan["eligible"], reason=plan["reason"], stage=plan["stage"])
        assert plan["eligible"] is False
        self.reject("used_token", self.request(token, rows, dim))
        result = self.run("refresh", f"/worlds/{self.world}/refresh")
        assert result.status.startswith("auto_published")
        assert result.sent == Counter()
        self.check_index(rows, dim)
        assert self.infinity.unexpected == []


def check_option(option, saved):
    """見積の数が、分からなければ null、分かるなら停止時点の DB と合うことを確かめる。"""
    label = option["rows"], option["dim"]
    wanted = {(found, option["dim"]) for found in expected_inputs(option["rows"])}
    actual = {"inputs": len(wanted), "reused": len(wanted & saved), "recompute": len(wanted - saved)}
    for name in COUNTS:
        assert option[name] is None or option[name] == actual[name], (label, name, actual)
    for name in SIZES:
        assert option[name] is None or type(option[name]) is int, (label, name)
    assert isinstance(option["warnings"], list) and type(option["allowed"]) is bool
    peak, final, free, margin = (option[name] for name in SIZES)
    if peak is not None and final is not None:
        assert peak >= final, label
    if None not in (peak, free, margin):
        assert margin <= free - peak, label
    if option["allowed"]:
        assert margin >= 0 if margin is not None else option["warnings"], label


def check_sources(by_marker, rows):
    """文書は自分の資料名を、表の見出しと行は自分のセル範囲を出典に持ち、束の先頭が全行を順に指すことを確かめる。"""
    for number in NOTES:
        assert f"note-{number}.docx" in by_marker[f"DELTA{number}A"]["doc_id"]
    heading = by_marker[HEADINGS[0]]
    assert input_id(heading["text"]) == HEADINGS, "列見出しが 1 つの断片にそろっていない"
    assert "parts.xlsx" in heading["doc_id"]
    assert {int(n) for n in re.findall(r"\d+", heading["locator"]["cell_range"])} == {1}
    assert not heading.get("row_group") and not heading.get("row_group_head_chunk_id"), "見出しが行の束に混ざった"
    table = [by_marker[f"X{i:03}"] for i in range(TABLE_ROWS)]
    for i, chunk in enumerate(table):
        assert "parts.xlsx" in chunk["doc_id"]
        assert {int(n) for n in re.findall(r"\d+", chunk["locator"]["cell_range"])} == {i + 2}, i   # 1 行目は見出し
        assert f"部品{i}" in re.findall(r"部品\d+", chunk["text"])
    ids = [chunk["chunk_id"] for chunk in table]
    assert len(set(ids)) == TABLE_ROWS
    assert [i for i, chunk in enumerate(table) if chunk.get("row_group")] == list(range(0, TABLE_ROWS, rows))
    for start in range(0, TABLE_ROWS, rows):
        assert table[start]["row_group"]["chunk_ids"] == ids[start:start + rows]
        assert {chunk["row_group_head_chunk_id"] for chunk in table[start + 1:start + rows]} == {ids[start]}


@pytest.fixture
def lab(auth_disabled, monkeypatch, tmp_path, conversions, request):  # noqa: F811
    assert embed_fill._EMBED_FLUSH_CHUNKS == SAVE_EVERY
    world = "test_resume88_" + uuid4().hex[:12]
    root = tmp_path / "docs"
    root.mkdir()
    for number in NOTES:
        write_note(root, number)
    write_parts_table(root)
    system = {"ollama_allowlist": [URL.removeprefix("https://")], "embed_provider": "ollama",
              "ai_registry": {URL: {"name": "検索用", "kind": "infinity",
                                    "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
              "ai_assignments": {"embed": {"connection": URL, "model": MODEL}},
              "infinity_embed_dim": DIM, "embed_table_max_rows": ROWS}
    infinity = Infinity()
    disk = Disk(world, infinity, indices._es_free_bytes, disk_estimate.docker_filesystems)
    inputs, real_key = {}, embed_cache._chunk_key

    def chunk_key(ec, text):
        # 値は変えない。DB のキーから本文へは戻せないため、対応だけを控える
        key = real_key(ec, text)
        if found := input_id(text):
            inputs[key] = found, ec["dim"]
        return key

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(llm, "urlopen_no_redirect", infinity.send)
    monkeypatch.setattr(indices, "_es_free_bytes", disk.free)
    monkeypatch.setattr(disk_estimate, "docker_filesystems", disk.filesystems)
    monkeypatch.setattr(embed_cache, "_chunk_key", chunk_key)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    try:
        yield Lab(request.node.name, world, root, infinity, disk, inputs, conversions)
    finally:
        disk.release()
        data = state.read(world)
        if data:
            for slot in (data["live"], data["standby"]):
                if slot and slot["slot"] == "B":
                    runtime.delete(world, slot)
        if store.get_world(world):
            worlds.delete(world)
        state.clear(world, unregistered=True)


@pytest.mark.slow
@pytest.mark.parametrize("rows, dim", [(20, 256), (50, 256), (20, 128), (50, 128)],
                         ids=["same", "rows_20_to_50", "dim_256_to_128", "rows_and_dim"])
def test_resume_with_chosen_plan(lab, rows, dim):
    first = lab.register_until_low()
    cache, saved = lab.vectors(), lab.saved()
    plan = lab.compare(rows, dim)
    assert (plan["rows"], plan["dim"]) == (ROWS, DIM)
    lab.reject("unknown_token", lab.request(plan["token"] + "x", rows, dim))
    lab.reject("cost_not_confirmed", lab.request(plan["token"], rows, dim, confirm=False))

    second = lab.resume("resumed", plan["token"], rows, dim)
    show(lab.case, "conversion", first=len(first.converted), again=len(first.converted & second.converted),
         newly=len(second.converted - first.converted))
    lab.check_resumed(second, plan, cache, saved, rows, dim)
    lab.check_index(rows, dim)
    lab.check_closed(plan["token"], rows, dim)


@pytest.mark.slow
def test_stop_again_after_changing_plan(lab):
    """条件を替えた再開がまた空き不足で止まっても、前の条件の分も今の条件の分も失わず、新しい token でだけ再開できる。"""
    rows, dim = 50, 128
    lab.register_until_low()
    before = lab.saved()
    old = lab.compare(rows, dim)
    lab.disk.arm(len(expected_inputs(rows)), before=len(lab.vectors()))
    lab.check_stopped(lab.resume("stopped_again", old["token"], rows, dim))

    cache, saved = lab.vectors(), lab.saved()
    assert before <= saved, "前の条件で保存した分が消えた"
    assert SAVE_EVERY <= len(saved - before) < len(expected_inputs(rows))
    assert {found_dim for _found, found_dim in saved - before} == {dim}
    other = lab.plan(rows=30, dim=dim)
    assert (30, dim) in {(option["rows"], option["dim"]) for option in other["options"]}
    plan = lab.compare(rows, dim)
    assert plan["token"] != old["token"]
    lab.reject("old_token", lab.request(old["token"], rows, dim))

    lab.check_resumed(lab.resume("resumed", plan["token"], rows, dim), plan, cache, saved, rows, dim)
    lab.check_index(rows, dim)
    lab.check_closed(plan["token"], rows, dim)
