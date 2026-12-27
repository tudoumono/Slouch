"""ES の空きの不足で止まるとき、先に送って受け取り済みのベクトルをキャッシュに残す試験。
入口は `build.index_world`。偽物は `test_infinity_ahead` の分に、ES の空きの応答と置き場の空き（`shutil.disk_usage`）を足し、届いた要求を数えるだけ。
"""
from __future__ import annotations

import shutil
import sqlite3
import threading
from concurrent.futures import Future, wait
from types import SimpleNamespace

import pytest
import test_infinity_ahead
import test_infinity_embedding
from test_embed_keep import _sent
from test_infinity_ahead import AHEAD, HEAD, LIMIT, _cached, _expected
from test_infinity_embedding import NEW, W, _build

from sherpa import embed_request, es_publish, llm
from sherpa.es import base, bulk, checkpoints, embed_cache, embed_fill
from sherpa.ingest import background
from sherpa.ingest.runs import full_run, unpublished

env, many = test_infinity_embedding.env, test_infinity_ahead.many   # pytest がこのモジュールの fixture として見つける

PLENTY = es_publish.MIN_FREE_BYTES * 10
ES_LOW = 1
GRAPH_LOW = 2 * 1024 ** 3   # 記録の理由で ES の停止と見分けられる値
RECEIVED = AHEAD | {HEAD, "本文01"}


@pytest.fixture
def space(many, monkeypatch):
    """先頭を塞いだまま先読みの上限まで送り、先頭を処理する直前の確かめで ES の空きを切らす。
    `low_at_head` を偽にすると、その確かめは通す（空きは試験が `cut` で切らす）。`arrived` は、空きを切らす前に待つ条件。"""
    s = SimpleNamespace(many=many, es=PLENTY, cache=PLENTY, at_low=lambda: None, reached=[], checks=0, requests=[],
                        low_at_head=True, head_turn=threading.Event(), arrived=lambda: AHEAD <= set(many.bodies))
    req, gated = base._req, llm.urlopen_no_redirect

    def cut():
        with many.changed:
            s.reached.append(many.changed.wait_for(s.arrived, timeout=3))
        s.es = ES_LOW
        s.at_low()

    def es_free():
        # 最初の `put` は何も送らないうちに確かめる。続く LIMIT-1 回の `put` の次が、先頭を処理する直前
        s.checks += bool(many.bodies)
        if s.checks != LIMIT:
            return s.es
        if s.low_at_head:
            cut()
        free = s.es   # 先頭を放す前に読む（放した後に切れる空きを、この確かめに混ぜない）
        s.head_turn.set()
        return free

    def fake_req(method, path, *args, **kw):
        if path != "/_nodes/stats/fs":
            return req(method, path, *args, **kw)
        return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": es_free()}}}}}

    def usage(path):
        if s.cache is None:
            raise OSError("statvfs")
        return SimpleNamespace(total=PLENTY * 2, used=PLENTY, free=s.cache)

    def counted(request, timeout=None):
        s.requests.append(request)
        return gated(request, timeout)

    s.cut = cut
    many.on_head = lambda: s.head_turn.wait(5)
    monkeypatch.setattr(base, "_req", fake_req)
    monkeypatch.setattr(shutil, "disk_usage", usage)
    monkeypatch.setattr(llm, "urlopen_no_redirect", counted)
    monkeypatch.setattr(background, "_stop_event", threading.Event())
    return s


def _stop_low(s, sent=RECEIVED) -> background.LowDiskStop:
    """空きの不足で止め、送信が残らず、計量が漏れも重なりもせず、送った本文が `sent` だけであることまで確かめる。"""
    with background.followup_scope(), pytest.raises(background.LowDiskStop) as caught:
        _build(s.many.slot)
    r = s.many
    assert s.reached == [True]
    assert r.active == 0 and r.peak <= 2 and r.env.es["B"].created == []
    assert {t for t in r.bodies if t.startswith("本文")} == sent
    # 計量は失敗した試行も 1 回と数える。`env.sent` は 503 を返した要求を含まないので、届いた要求の全部と比べる
    assert sum(kw["calls"] for args, kw in r.env.usage if args[0] == "embed") == len(s.requests)
    return caught.value


def test_received_vectors_are_saved_and_not_sent_again(space, monkeypatch):
    r, writers = space.many, set()
    write = embed_cache._embed_cache_write_batch

    def record(*args, **kw):
        writers.add(threading.get_ident())
        return write(*args, **kw)

    monkeypatch.setattr(embed_cache, "_embed_cache_write_batch", record)
    stop = _stop_low(space)
    assert stop.free_bytes == ES_LOW and not stop.other_reasons
    assert len(space.requests) == len(r.env.sent)
    assert _cached(r) == _expected(RECEIVED) and writers == {threading.get_ident()}
    assert sorted(t for t in r.bodies if t.startswith("本文")) == sorted(RECEIVED)   # 止まるまでに送り直していない
    r.env.ok_texts.clear()
    assert _build(r.slot).get("error") is None
    assert sorted(_sent(r.env)) == sorted(set(r.texts.values()) - RECEIVED)   # 宛先の印も残り、保存した文で比べ直さない
    assert _cached(r) == _expected(r.texts.values())


def test_groups_behind_a_saved_head_are_saved_when_the_next_check_is_low(space):
    def on_head():   # 先頭を処理する直前の確かめは通し、先頭の応答を待つ間に空きを切らす
        space.head_turn.wait(5)
        space.cut()

    space.low_at_head, space.many.on_head = False, on_head
    assert _stop_low(space).free_bytes == ES_LOW
    assert space.checks > LIMIT   # 止めたのは、先頭を保存した後の確かめ
    assert _cached(space.many) == _expected(RECEIVED)


@pytest.mark.parametrize("cache_free, reported", [(es_publish.MIN_FREE_BYTES, ES_LOW), (None, None)])
def test_nothing_is_written_without_known_room_for_the_cache(space, cache_free, reported):
    space.at_low = lambda: setattr(space, "cache", cache_free)
    assert _stop_low(space).free_bytes == reported
    assert _cached(space.many) == {}


def test_groups_are_sent_one_by_one_when_the_cache_could_not_keep_them(space):
    """キャッシュの置き場が下限ちょうどなら先に送らない。どこで止まっても、送った分は全部残る。"""
    r, sent = space.many, {f"本文{i:02d}" for i in range(6)}
    r.on_head = lambda: None
    space.cache, space.arrived = es_publish.MIN_FREE_BYTES, lambda: True
    # 1 まとまりにつき 2 回（受け取る時と処理する直前）確かめるので、LIMIT 回目は 4 つ目のまとまりを送る直前
    assert _stop_low(space, sent).free_bytes == ES_LOW
    assert r.peak == 1 and _cached(r) == _expected(sent)
    space.es = PLENTY
    with background.followup_scope():
        assert _build(r.slot).get("error") is None
    assert r.peak == 1 and _cached(r) == _expected(r.texts.values())


def test_groups_are_sent_one_by_one_when_parallel_bulk_writes_could_use_up_the_room(space):
    """キャッシュの増分は入っても、ES の並列の bulk と同じディスクなら足りなくなる空きでは、先に送らない。"""
    r = space.many

    def on_head():
        with r.changed:
            r.changed.wait_for(lambda: r.peak > 1, timeout=0.3)

    r.on_head, space.low_at_head = on_head, False
    space.cache = es_publish.MIN_FREE_BYTES + bulk._ES_BULK_PARALLEL * bulk._ES_BULK_BATCH_MAX_BYTES
    with background.followup_scope():
        assert _build(r.slot).get("error") is None
    assert r.peak == 1 and _cached(r) == _expected(r.texts.values())


def _build_beside_graph(s, monkeypatch, failure, first, also=lambda: None) -> dict:
    """グラフと ES を並行して作る段（`unpublished.build_indexes`・`full_run._stage_es_build`）を通し、`first` の側から順に止めて、回の記録を返す。
    "es" は ES の不足が分かって止まる直前、"graph" は取り込みのスレッドが先頭の応答を待つ間に、グラフの書き込みを `failure` で終わらせる。
    `also` はその直後に呼ぶ。偽物はグラフの書き込みと、作り直しに決める判断だけ。"""
    r, ended, collecting = s.many, Future(), threading.Event()
    collect = embed_fill._Sending.collect

    def fail_graph():
        ended.set_result(failure)
        s.reached.append(not wait([checkpoints._graph_job.get()], timeout=3).not_done)
        also()

    def note(sending, metrics):
        collecting.set()
        return collect(sending, metrics)

    def on_head():
        s.head_turn.wait(5)
        collecting.wait(3)
        s.cut()

    s.at_low = fail_graph
    if first == "graph":
        s.low_at_head, r.on_head = False, on_head
    rs = SimpleNamespace(world=W, replace_row=None, sig="sig", manifest={}, drep={}, esr=None, es_held=None, early_embed=None,
                         neo4j_env=None, neo4j_duration_sec=0.0, progress=lambda *a, **kw: None, es_progress=None,
                         record=lambda status, **kw: {"status": status, **kw})
    with monkeypatch.context() as m, background.followup_scope():
        m.setattr(embed_fill._Sending, "collect", note)
        m.setattr(full_run.replace_guard, "indexed_es", lambda row: None)
        m.setattr(full_run.partial, "build_world", lambda world, **kw: (_build(r.slot), None))
        record = unpublished.build_indexes(rs, lambda rs: ended.result(10), full_run._stage_es_build)
    assert s.reached == [True, True]
    assert r.active == 0 and r.peak <= 2 and r.env.es["B"].created == []
    assert sum(kw["calls"] for args, kw in r.env.usage if args[0] == "embed") == len(s.requests)
    return record


@pytest.mark.parametrize("first, stopped_by", [("es", ES_LOW), ("graph", GRAPH_LOW)])
def test_received_vectors_are_saved_when_the_graph_is_also_out_of_space(space, monkeypatch, first, stopped_by):
    r = space.many
    record = _build_beside_graph(space, monkeypatch, background.LowDiskStop(GRAPH_LOW), first)
    assert record["status"] == "failed" and record["interrupted"] is True
    assert record["stop"] == background.stop_record(background.LowDiskStop(stopped_by))   # 先に止まった側の理由が残る
    assert sorted(t for t in r.bodies if t.startswith("本文")) == sorted(RECEIVED)   # 止まった後に送っていない
    assert _cached(r) == _expected(RECEIVED)
    r.env.ok_texts.clear()
    assert _build(r.slot).get("error") is None
    assert sorted(_sent(r.env)) == sorted(set(r.texts.values()) - RECEIVED)


@pytest.mark.parametrize("first", ["es", "graph"])
@pytest.mark.parametrize("guarded", ["user_stop", "cache_low", "other_failure", "replaced_model"])
def test_saving_beside_a_failed_graph_keeps_the_other_protections(space, monkeypatch, first, guarded):
    r, failure, also = space.many, background.LowDiskStop(GRAPH_LOW), lambda: None
    if guarded == "user_stop":
        also = background.request_stop
    elif guarded == "cache_low":
        also = lambda: setattr(space, "cache", es_publish.MIN_FREE_BYTES)  # noqa: E731
    elif guarded == "other_failure":
        failure = ConnectionError()
    else:
        def swap(texts):
            if "本文08" in texts:
                with r.changed:
                    r.env.flavor[NEW] = 0
                    r.changed.notify_all()

        r.on_request, space.arrived = swap, lambda: r.env.flavor[NEW] == 0
    assert _build_beside_graph(space, monkeypatch, failure, first, also)["status"] == "failed"
    assert _cached(r) == {}
    assert {t for t in r.bodies if t.startswith("本文")} <= RECEIVED


def test_failed_group_is_left_out_and_the_others_are_saved(space):
    r = space.many
    r.fail = "本文04"
    _stop_low(space)
    assert len(space.requests) - len(r.env.sent) == 1 + embed_request._RETRY_MAX_RETRIES   # 503 の 1 要求と、その再送だけ
    assert _cached(r) == _expected(RECEIVED - {"本文04", "本文05"})


def test_vectors_of_a_replaced_model_are_not_saved(space):
    r = space.many

    def swap(texts):   # 塞いだ先頭は、中身が替わった後に答える
        if "本文08" in texts:
            with r.changed:
                r.env.flavor[NEW] = 0
                r.changed.notify_all()

    r.on_request = swap
    space.arrived = lambda: r.env.flavor[NEW] == 0
    # 違うモデルと分かった後は、送信待ちの最後のまとまりも送らない
    assert _stop_low(space, RECEIVED - {"本文10", "本文11"}).free_bytes == ES_LOW
    assert _cached(r) == {}


def test_stop_request_is_not_delayed_by_saving(space):
    space.at_low = background.request_stop
    _stop_low(space)
    assert _cached(space.many) == {}


def test_write_failure_is_reported_beside_the_original_stop(space):
    def refuse_writes():
        conn = sqlite3.connect(str(embed_cache._embed_cache_db_path(W)))
        conn.execute("CREATE TRIGGER refuse BEFORE INSERT ON kv3 BEGIN SELECT RAISE(ABORT, 'refused'); END")
        conn.commit()
        conn.close()

    space.at_low = refuse_writes
    stop = _stop_low(space)
    assert stop.free_bytes == ES_LOW and stop.failure_reason is None
    assert [f["reason"] for f in background.stop_record(stop)["flags"]] == ["low_disk_stop:0.0", "embed_cache_write_failed"]
    assert _cached(space.many) == {}
