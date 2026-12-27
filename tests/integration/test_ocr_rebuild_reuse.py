"""OCR の結果を検索へ反映した後、索引の作り直しと公開世代の切り替えで、読み直し・余分な送信・重複が無いことを実 PG・ES・Neo4j で確かめる。

原本・登録・OCR・後追い・検索の確かめは `test_unattended_ocr` のものをそのまま使う。
エンジンは代替と実 PaddleOCR の 2 通り。実 PaddleOCR は `SYNTH_OCR_MODELS` があるときだけ動く。
"""
from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

import pytest
import test_unattended_ocr as ocr

from sherpa import store
from sherpa.es import embed_keep, indices
from sherpa.ingest import derived_generation
from sherpa.publication import binding, runtime, state, updates
from sherpa.store import ocr_cache_carry, ocr_documents, ocr_jobs, ocr_refresh_runs

pytestmark = pytest.mark.slow

site = ocr.site
paddle = ocr.paddle

PLACES = [ocr.SCAN_PLACE, ocr.PAGE_PLACE, ocr.SHEET_PLACE, *ocr.OTHER_PLACES]
DOCUMENTS = len({rel for _, rel, _ in PLACES})
ADDED, ADDED_WORD = "mixed/added.pdf", "ADDEDLAYER5021"
PROBES = {*embed_keep.REF_TEXTS, "dimension probe"}     # 接続先の確かめに送る決まった文


class CountingEngine:
    """元のエンジンに読ませた回数を数える。仕事の数では、取り置きから戻した分と読み直しを見分けられない。"""

    def __init__(self, inner):
        self._inner = inner
        self.reads = 0

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name != "predict_monitored":
            return value

        # ワーカーは `predict_monitored` があればそちらだけを呼ぶ。素通しすると実 PaddleOCR の読み取りを数え損なう
        def counted(*args, **kwargs):
            self.reads += 1
            return value(*args, **kwargs)
        return counted

    def predict(self, image_bytes, *, media_type):
        self.reads += 1
        return self._inner.predict(image_bytes, media_type=media_type)


@pytest.fixture(params=["substitute", "paddle"])
def engine(request):
    return CountingEngine(
        ocr.SubstituteEngine() if request.param == "substitute" else request.getfixturevalue("paddle"))


@pytest.fixture
def switchable(site):
    """`site` の後始末は B の公開先を消さないので、先に消す。"""
    yield site
    data = state.read(site.world)
    for slot in (data["live"], data["standby"]) if data else ():
        if slot and slot["slot"] == "B":
            runtime.delete(site.world, slot)


def ocr_rows(site):
    """公開中の索引にある OCR の断片すべて。重複も見えるよう、集合にしない。"""
    with site.published():
        rows = ocr.indexed(site.world, "")
    return sorted((row["doc_id"], row["text"]) for row in rows if row.get("extraction_method") == "ocr_text")


def physical_index(site):
    with site.published():
        name, = indices._alias_targets(site.world)
    return name


def ocr_texts(embedder):
    return [text for text in embedder.texts if any(word in ocr.plain(text) for word in ocr.COLOURS)]


def add_ocr(site, engine):
    """画像の文字を読んで検索へ反映し、引けることを確かめる。索引の OCR の断片を返す。"""
    _, started = ocr.settle(site, engine, PLACES)
    assert engine.reads > 0 and started == DOCUMENTS
    assert {word for text in ocr_texts(site.embedder) for word in ocr.COLOURS if word in ocr.plain(text)} == {
        word for word, _, _ in PLACES}
    ocr.check_all_found(site, PLACES)
    rows = ocr_rows(site)
    assert rows
    site.embedder.texts.clear()      # 上の検索の質問を、この後の送信に数えない
    return rows


def check_recorded(site, engine, places):
    """公開中の世代に `places` の全文書の OCR の記録だけがあり、今の設定で公開まで済んでいることを確かめる。

    ワーカーは文書の最後の仕事を終えたときに公開するので、`ocr.run_ocr` の後に公開待ちは残らない。
    """
    expected = sorted({rel for _, rel, _ in places})
    profile = engine.engine_profile_hash
    with updates.ocr_live() as available:
        assert available
        assert sorted(ocr_documents.list_tracked_documents(site.world)) == expected
        assert ocr_documents.list_unpublished_documents(engine_profile_hash=profile) == []
        published = ocr_documents.published_documents(site.world)
        assert sorted(row["source_rel_path"] for row in published) == expected
        assert {row["engine_profile_hash"] for row in published} == {profile}


def request_operation(site, action, **params):
    path = f"/admin/publication/{site.world}"
    token = site.client.get(path).json()["token"]
    return site.client.post(path, json={"action": action, "token": token, **params})


def operate(site, action, **params):
    response = request_operation(site, action, **params)
    assert response.status_code == 200, response.text
    return response.json()


def generation_of(site, slot):
    with binding.select(site.world, slot):
        return derived_generation.generation_id_for(store.get_world(site.world)["last_sig"])


def refresh_run(site, slot, world=None):
    """`slot` の側にある、今の原本の署名の展開の回。"""
    generation = generation_of(site, slot)
    with binding.select(site.world, slot), store._connect() as connection:
        row, = connection.execute(
            "SELECT * FROM ocr_refresh_runs WHERE world=%s AND canonical_generation_id=%s",
            (world or site.world, generation)).fetchall()
    return row


def expand_halfway(site, engine, slot, world=None):
    """`slot` の側の展開を途中まで進め、lease が有効なままの回を返す。

    辿る順で最後の原本を cursor にする。先頭に戻らず続きから進めると、ほかの原本の記録ができずに試験が落ちる。
    """
    world, profile = world or site.world, engine.engine_profile_hash
    generation = generation_of(site, slot)
    with binding.select(site.world, slot):
        queued = ocr_refresh_runs.enqueue_refresh_run(world, generation, profile, force=True)
        # 構築の間に切れない長さにする
        run = ocr_refresh_runs.lease_refresh_run(
            "test-stopped", world=world, engine_profile_hash=profile, lease_seconds=3600)
        assert run["id"] == queued["id"]
        assert ocr_refresh_runs.update_refresh_run_progress(
            run["id"], run["lease_token"], cursor_rel_path=ocr.SCAN, selected_delta=1, excluded_delta=0,
            failed_binding_delta=0, jobs_delta=1, lease_seconds=3600)
    return run


def expire_lease(site, slot, run):
    """最後の試行の途中でワーカーが落ち、lease の期限が過ぎた形にする。"""
    with binding.select(site.world, slot), store._connect() as connection:
        connection.execute(
            "UPDATE ocr_refresh_runs SET attempts=max_attempts, lease_expires_at=now() - interval '1 second' "
            "WHERE id=%s", (run["id"],))


def check_restarted(site, slot, run):
    """同じ行が先頭からの待ちに戻り、前の lease の持ち主がもう書けないことを確かめる。"""
    row = refresh_run(site, slot)
    assert (row["id"], row["status"], row["attempts"]) == (run["id"], "queued", 0)
    assert (row["cursor_rel_path"], row["manifests_processed"], row["lease_token"]) == (None, 0, None)
    with binding.select(site.world, slot):
        assert ocr_refresh_runs.complete_refresh_run(run["id"], run["lease_token"]) is None
        assert ocr_refresh_runs.pause_refresh_run(run["id"], run["lease_token"], error_code="late") is None
    assert refresh_run(site, slot) == row


def cache_row(world, digit, engine):
    """どの仕事からも使われていない、形の正しい取り置き。"""
    payload = {"unused": digit}
    return {"world": world, "input_fingerprint": "sha256:" + digit * 64,
            "engine_profile_hash": engine.engine_profile_hash, "result_hash": ocr_jobs._result_hash(payload),
            "result_payload": payload, "created_at": datetime.now(UTC)}


def test_index_rebuild_restores_ocr_without_reading_or_sending_again(engine, site):
    before = add_ocr(site, engine)
    reads, index = engine.reads, physical_index(site)

    # 数件の資料に 1 件足すと、変わった文書の割合が境目を超え、索引は全体の作り直しになる
    ocr.write_pdf(site.root / ADDED, ["Addedlayer5021"])
    site.refresh()
    record = max(store.list_ingest_runs(site.world), key=lambda run: run["id"])
    update = record["extraction_snapshot"]["es"]["update"]
    assert update["mode"] == "full", update
    assert physical_index(site) != index
    assert ocr_rows(site) == []      # 作り直しで一度消えていないと、入れ直しを確かめたことにならない

    # 画像の無い PDF も、読み取り 0 件の結果が公開され、後追いでは 1 文書として反映済みになる
    settled = [*PLACES, (ADDED_WORD, ADDED, None)]
    _, started = ocr.settle(site, engine, settled)
    assert started == DOCUMENTS + 1
    assert engine.reads == reads
    sent =[text for text in site.embedder.texts if text not in PROBES]
    assert len(sent) == 1 and ADDED_WORD in ocr.plain(sent[0]), sent      # 足した資料の本文だけを送る
    assert ocr_rows(site) == before
    ocr.check_all_found(site, PLACES)
    with site.published():
        row, = ocr.indexed(site.world, ADDED_WORD)
    assert row["doc_id"] == ADDED

    site.embedder.texts.clear()
    assert ocr.settle(site, engine, settled) == (0, 0)
    assert engine.reads == reads and ocr_texts(site.embedder) == []
    assert ocr_rows(site) == before


def test_generation_switch_and_rollback_reuse_ocr_results(engine, switchable):
    site = switchable
    before = add_ocr(site, engine)
    reads, index = engine.reads, physical_index(site)
    generation = state.read(site.world)["live"]["id"]

    with ocr.loopback_embedder() as second:
        # 前の接続先の登録は残す。外すと、切り戻した後の検索と後追いが許可されない
        site.system["ai_registry"] = {
            **site.system["ai_registry"],
            second.url: {"name": "切り替え先", "kind": "infinity",
                         "models": [{"name": ocr.MODEL, "embed": True, "rerank": False}]}}
        site.system["ai_assignments"] = {"embed": {"connection": second.url, "model": ocr.MODEL}}

        built = operate(site, "build")
        assert not built["blocked"], built["blocked"]
        assert built["live"]["slot"] == "A" and built["standby"]["slot"] == "B"
        assert operate(site, "switch", slot="B")["live"]["slot"] == "B"
        assert state.read(site.world)["live"]["id"] != generation

        ocr.run_ocr(engine)
        check_recorded(site, engine, PLACES)
        _, started = ocr.settle(site, engine, PLACES)
        assert started == DOCUMENTS
        assert engine.reads == reads
        assert ocr_texts(site.embedder) == []
        # 新しい接続先へ 1 回送るのは要る送信。同じ文の 2 回目だけを余分とみなす
        assert [text for text, count in Counter(ocr_texts(second)).items() if count > 1] == []
        assert ocr_rows(site) == before
        ocr.check_all_found(site, PLACES)

        second.texts.clear()
        site.embedder.texts.clear()
        assert ocr.settle(site, engine, PLACES) == (0, 0)
        assert engine.reads == reads
        assert ocr_texts(second) == [] and ocr_texts(site.embedder) == []

        assert operate(site, "switch", slot="A")["live"]["slot"] == "A"
        assert state.read(site.world)["live"]["id"] == generation
        ocr.settle(site, engine, PLACES)
        assert engine.reads == reads
        assert ocr_texts(second) == [] and ocr_texts(site.embedder) == []
        assert physical_index(site) == index
        assert ocr_rows(site) == before
        ocr.check_all_found(site, PLACES)


def test_rebuild_in_both_directions_carries_only_current_ocr_results(switchable):
    """A→B と B→A の作り直しで、変更・削除の後の結果だけを読み直しなしで使い、古い版と他の資料フォルダの結果を持ち込まない。"""
    site, engine = switchable, CountingEngine(ocr.SubstituteEngine())
    add_ocr(site, engine)

    (site.root / ocr.BOOK).unlink()
    site.refresh()
    kept = [ocr.SCAN_PLACE, ocr.PAGE_PLACE, *ocr.OTHER_PLACES]
    ocr.settle(site, engine, kept)
    reads = engine.reads
    other = site.world + "_other"
    unused, foreign = cache_row(site.world, "0", engine), cache_row(other, "1", engine)
    try:
        assert ocr_cache_carry.insert_rows([unused, foreign]) == (2, 0)
        operate(site, "build")
        with binding.select(site.world, state.read(site.world)["standby"]):
            carried = list(ocr_cache_carry.iter_rows())
    finally:
        with store._connect() as connection:
            connection.execute("DELETE FROM public.ocr_result_cache WHERE world=%s", (other,))
    assert carried and {row["world"] for row in carried} == {site.world}
    assert unused["input_fingerprint"] not in {row["input_fingerprint"] for row in carried}

    assert operate(site, "switch", slot="B")["live"]["slot"] == "B"
    ocr.run_ocr(engine)
    check_recorded(site, engine, kept)
    ocr.settle(site, engine, kept)
    assert engine.reads == reads
    ocr.check_absent(site, "ZEBRASHEET")
    ocr.check_all_found(site, kept)

    # B で読んだ新しい中身を、作り直した A が読み直さずに使う
    ocr.write_pdf(site.root / ocr.SCAN, [ocr.picture("ZEBRANEW"), ocr.picture("ZEBRAPAGE")])
    site.refresh()
    changed = [("ZEBRANEW", ocr.SCAN, 1), ocr.PAGE_PLACE, *ocr.OTHER_PLACES]
    ocr.settle(site, engine, changed)
    assert engine.reads > reads
    reads = engine.reads

    assert operate(site, "refresh", slot="A")["standby"]["slot"] == "A"
    assert operate(site, "switch", slot="A")["live"]["slot"] == "A"
    ocr.run_ocr(engine)
    check_recorded(site, engine, changed)
    ocr.settle(site, engine, changed)
    assert engine.reads == reads
    for word in ("ZEBRASCAN", "ZEBRASHEET"):
        ocr.check_absent(site, word)
    ocr.check_all_found(site, changed)


@pytest.mark.parametrize("stopped", ["paused", "expired"])
def test_standby_rebuild_restarts_unfinished_expansion(stopped, switchable):
    """待機側に同じ署名の展開が途中で残っていても、作り直しが受け付けられ、全文書を辿り直す。"""
    site, engine = switchable, CountingEngine(ocr.SubstituteEngine())
    add_ocr(site, engine)
    reads = engine.reads
    operate(site, "build")
    data = state.read(site.world)
    live, standby = data["live"], data["standby"]
    live_run = refresh_run(site, live)

    run = expand_halfway(site, engine, standby)
    if stopped == "paused":
        with binding.select(site.world, standby):
            assert ocr_refresh_runs.pause_refresh_run(run["id"], run["lease_token"], error_code="stopped")
    else:
        expire_lease(site, standby, run)
    assert refresh_run(site, standby)["cursor_rel_path"] == ocr.SCAN

    assert operate(site, "refresh", slot="B")["live"]["id"] == live["id"]
    check_restarted(site, state.read(site.world)["standby"], run)
    assert refresh_run(site, live) == live_run

    assert operate(site, "switch", slot="B")["live"]["slot"] == "B"
    ocr.run_ocr(engine)
    check_recorded(site, engine, PLACES)
    ocr.settle(site, engine, PLACES)
    assert engine.reads == reads
    ocr.check_all_found(site, PLACES)


def test_standby_rebuild_keeps_active_lease_and_other_worlds(switchable):
    """有効な lease は奪わずに断り、期限が過ぎれば作り直せる。全資料フォルダで共通の A の表でも、ほかの行に触れない。

    断った後の待機側へは切り替えられず、公開側は変わらない。作り直しが済めば切り替えられる。
    """
    site, engine = switchable, CountingEngine(ocr.SubstituteEngine())
    add_ocr(site, engine)
    reads = engine.reads
    operate(site, "build")
    assert operate(site, "switch", slot="B")["live"]["slot"] == "B"
    data = state.read(site.world)
    live, standby = data["live"], data["standby"]
    live_run = refresh_run(site, live)
    other = site.world + "_other"
    try:
        other_run = expand_halfway(site, engine, standby, other)
        run = expand_halfway(site, engine, standby)
        # 期限切れにするのは lease を全部取った後。lease の取得は、試行を使い切った期限切れの回を失敗にする
        expire_lease(site, standby, other_run)
        active, foreign = refresh_run(site, standby), refresh_run(site, standby, other)

        response = request_operation(site, "refresh", slot="A")
        assert response.status_code == 409, response.text
        assert refresh_run(site, standby) == active

        # 断られた作り直しは待機側を書き換えた後なので、公開側に出せてはいけない
        failed = state.read(site.world)
        assert failed["live"] == live and not failed["busy"]
        assert (failed["standby"]["slot"], failed["standby"]["status"]) == ("A", "failed")
        response = request_operation(site, "switch", slot="A")
        assert response.status_code == 409, response.text
        # 同じ 409 でも、確認用の token の食い違いで断られたのでは検査にならない
        assert "切り替え条件を確認してください。" in response.text
        assert state.read(site.world) == failed
        view = site.client.get(f"/admin/publication/{site.world}").json()
        assert (view["live"]["slot"], view["live"]["id"]) == ("B", live["id"])
        assert "構築が完了していません。" in view["blocked"]
        assert refresh_run(site, standby) == active
        assert refresh_run(site, live) == live_run

        expire_lease(site, standby, run)
        rebuilt = operate(site, "refresh", slot="A")
        assert rebuilt["live"]["id"] == live["id"]
        assert (rebuilt["standby"]["status"], rebuilt["blocked"], rebuilt["failure"]) == ("ready", [], None)
        check_restarted(site, state.read(site.world)["standby"], run)
        assert refresh_run(site, standby, other) == foreign
        assert refresh_run(site, live) == live_run
    finally:
        with store._connect() as connection:
            connection.execute("DELETE FROM public.ocr_refresh_runs WHERE world=%s", (other,))

    switched = operate(site, "switch", slot="A")["live"]
    assert (switched["slot"], switched["id"]) == ("A", rebuilt["standby"]["id"])
    ocr.run_ocr(engine)
    check_recorded(site, engine, PLACES)
    assert engine.reads == reads


def test_standby_build_rejects_old_ocr_columns_before_changing_anything(switchable):
    """前の版で作った B の OCR の表に列が足りなければ、待機側を書き換える前に断り、列も足さない。"""
    site = switchable
    operate(site, "build")
    before = state.read(site.world)
    with store._connect() as connection:
        connection.execute(
            f"ALTER TABLE {binding.schema(site.world)}.ocr_documents DROP COLUMN failed_inputs")
    assert runtime.storage.missing_ocr_columns(site.world) == ["ocr_documents.failed_inputs"]

    for action, params in (("refresh", {"slot": "B"}), ("build", {"overwrite": True})):
        response = request_operation(site, action, **params)
        assert response.status_code == 409, response.text
        assert "ocr_documents.failed_inputs" in response.text
    after = state.read(site.world)
    assert (after["live"], after["standby"]) == (before["live"], before["standby"])
    assert runtime.storage.missing_ocr_columns(site.world) == ["ocr_documents.failed_inputs"]
