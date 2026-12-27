"""初回の変換後の容量確認を、実物の adjust を通して同一ディスクの境界で検証する。

書庫内の xlsx を一件だけ登録した初回構築を想定する。断片の列は合成し、補正の計算は実物を使う。
索引と埋め込みが同じディスクに載るとき、補正後の合計に一バイト足りなければ止まり、丁度なら通る。
前提：必要量の合計は「予備込みの索引の必要量」と「埋め込みの必要量」の和とする。
"""
import math
import socket
import sqlite3
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate, es_publish
from sherpa.es import initial_volume
from sherpa.ingest import background

WORLD = "synthetic-a"
NAME = "合成書庫.zip/内側/合成資料.xlsx"
MANIFEST = {NAME: (0, 0, 1)}
DOC = {"name": NAME}
RAG_EXTS = frozenset({".xlsx"})
DIM = 8
EC = {"dim": DIM}
SHARED_KEY = ("共有ディスク",)
FLOOR = disk_estimate.COEFS["xlsx"].es_chunk_bytes

# 下限で数える短い行、下限を超える多バイトの行、ベクトルを付けない行を混ぜる。
ROWS = (
    [("短い行", False)] * 3000
    + [("合" * (int(FLOOR) + 1), False)] * 5
    + [("対象外", True)] * 7
)



def _expected():
    """補正後の必要量を、合成した行から adjust とは別に求める。"""
    size = sum(max(FLOOR, len(text.encode("utf-8"))) for text, _ in ROWS)
    vectors = sum(not skip for _, skip in ROWS)
    vector_bytes = vectors * DIM * disk_estimate._ES_VECTOR_BYTES_PER_DIM
    es = math.ceil((size + vector_bytes) * disk_estimate._ES_PEAK_FACTOR)
    cache = vectors * disk_estimate._cache_row_bytes(DIM)
    base = disk_estimate.manifest_needs(MANIFEST, DIM)
    assert es > base["es"], "索引の補正が働く合成量になっていない"
    assert cache > base["embed"], "埋め込みの補正が働く合成量になっていない"
    es_need = es_publish.space_need(0, es)
    return SimpleNamespace(
        es_need=es_need,
        cache=cache,
        total=es_need + cache,
        base_total=es_publish.space_need(0, base["es"]) + base["embed"],
    )


@pytest.fixture
def env(monkeypatch, tmp_path):
    """断片の列・空き容量・OCR 設定を合成し、外部通信と DB 接続を禁止する。"""
    state = SimpleNamespace(
        free=0, chunk_calls=[], es_probes=0, warnings=[], blocked=[],
        derived=tmp_path / "derived",
    )

    def forbid(label):
        def blocked(*args, **kwargs):
            # 例外は容量不足の停止に変換され得るので、試行自体も記録して後で確かめる。
            state.blocked.append(label)
            raise AssertionError(f"通信は禁止されています: {label}")
        return blocked

    def records(world, doc, derived, rag_exts):
        state.chunk_calls.append((world, doc, derived, rag_exts))
        rows = (
            (f"合成断片-{i}", {"text": text}, None, skip)
            for i, (text, skip) in enumerate(ROWS)
        )
        return rows, None

    def es_free_bytes():
        state.es_probes += 1
        return state.free

    def place_filesystems(world):
        # 索引と埋め込みに同じ識別子を与え、同一ディスクとして合算させる。
        return {
            "es": disk_estimate.Fs(SHARED_KEY, state.free),
            "embed": disk_estimate.Fs(SHARED_KEY, state.free),
        }

    def record_warning(message, *args, **kwargs):
        state.warnings.append(message % args if args else message)

    monkeypatch.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda *args, **kwargs: False)
    monkeypatch.setattr(socket.socket, "connect", forbid("ソケット接続"))
    monkeypatch.setattr(socket.socket, "connect_ex", forbid("ソケット接続（戻り値型）"))
    monkeypatch.setattr(socket, "create_connection", forbid("接続の作成"))
    monkeypatch.setattr(socket, "getaddrinfo", forbid("名前解決"))
    monkeypatch.setattr(sqlite3, "connect", forbid("SQLite 接続"))

    monkeypatch.setattr(initial_volume.doc_chunks, "_iter_doc_chunk_records", records)
    monkeypatch.setattr(disk_estimate, "place_filesystems", place_filesystems)
    # 登録済みキャッシュの照会は DB を読み得るため、登録のない初回として素通しする。
    monkeypatch.setattr(
        disk_estimate, "registration_cache_needs", lambda needs, world, dim: dict(needs))
    monkeypatch.setattr(es_publish.indices, "_index_meta_read", lambda world: (None, False))
    monkeypatch.setattr(es_publish.indices, "_es_free_bytes", es_free_bytes)
    monkeypatch.setattr(es_publish._log, "warning", record_warning)
    monkeypatch.setattr(initial_volume.base._log, "warning", record_warning)

    yield state
    assert state.blocked == [], "禁止した通信または DB 接続が試みられた"


def _check(env, estimate):
    with es_publish.watch_rebuild(estimate):
        es_publish.check_staged_volume(WORLD, EC, [DOC], env.derived, RAG_EXTS)


def _assert_measured_once(env):
    assert env.chunk_calls == [(WORLD, DOC, env.derived, RAG_EXTS)], (
        "書庫内の xlsx が一度だけ計測されていない")


def test_shared_disk_one_byte_short_stops(env):
    """補正後の合計に一バイト足りなければ、構築を始める前に止まる。"""
    expected = _expected()
    env.free = expected.total - 1
    # 索引だけ、または補正前の合計なら足りる量にし、補正後の合算で止まることを示す。
    assert env.free >= expected.es_need, "索引単独でも不足しており、合算の検証にならない"
    assert env.free >= expected.base_total, "補正前でも不足しており、補正の検証にならない"

    with pytest.raises(background.LowDiskStop):
        _check(env, es_publish.RebuildEstimate(WORLD, MANIFEST, initial=True))

    _assert_measured_once(env)
    assert env.es_probes == 0, "合算の確認より後の工程まで進んでいる"
    # 想定外の例外も同じ停止になるため、確認失敗の警告がないことで区別する。
    assert env.warnings == [], "容量不足ではなく、確認処理の失敗で止まっている"


def test_shared_disk_exact_total_passes(env):
    """補正後の合計と丁度同じ空きがあれば通り、補正後の必要量が見積もりに残る。"""
    expected = _expected()
    env.free = expected.total
    estimate = es_publish.RebuildEstimate(WORLD, MANIFEST, initial=True)

    _check(env, estimate)

    _assert_measured_once(env)
    assert env.es_probes == 1, "索引の開始前確認が一度だけ行われていない"
    assert env.warnings == [], "通過したのに警告が出ている"
    assert estimate.need == expected.es_need, "索引の必要量が補正後の値になっていない"
    assert estimate.cache == expected.cache, "埋め込みの必要量が補正後の値になっていない"
    assert estimate.dim == DIM, "次元数が揃っておらず、補正前の見積もりで上書きされ得る"
