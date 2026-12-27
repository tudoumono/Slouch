"""管理画面の受付とワーカーから実索引を作り、未取り込みの資料を補充に混ぜない。"""
import io
import json
import re
import shutil
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, llm, store, worlds
from sherpa.es import embed_keep, indices, missing_vectors
from sherpa.publication import binding, runtime, state

NOTE_COUNT = 100
NOTE_MARKER = re.compile(r"DELTA\d{3}[A-Z]")


def write_note(root, number, revision="A"):
    """1段落だけの docx を書き、(ファイル名, 本文の識別子) を返す。"""
    name, marker = f"note-{number:03}.docx", f"DELTA{number:03}{revision}"
    machine = ("送風機", "圧縮機", "昇降機", "冷却塔", "発電機", "給水弁", "搬送台車", "乾燥炉", "計量器", "集塵機")[number % 10]
    place = ("北棟", "南棟", "東倉庫", "西倉庫", "地下室", "屋上", "中庭", "正門脇", "検査室", "積込場")[number // 10 % 10]
    body = f"点検記録{marker}。{place}に置いた{machine}を担当者が点検し、異音と油漏れがないことを確かめて台帳に記入した。"
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    word = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
    parts = {
        "[Content_Types].xml":
            f'<Types xmlns="{package}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Override PartName="/word/document.xml" ContentType="{word}"/></Types>',
        "_rels/.rels":
            f'<Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}" Target="word/document.xml"/></Relationships>',
        "word/document.xml":
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body><w:p><w:r><w:t>{body}</w:t></w:r></w:p></w:body></w:document>",
    }
    with zipfile.ZipFile(root / name, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, xml in parts.items():
            archive.writestr(path, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + xml)
    return name, marker


@pytest.fixture
def conversions(monkeypatch):
    """実処理を通したまま、(キャッシュから戻さず処理した資料名, 先読みで変換に回した資料名) を記録する。"""
    from sherpa.ingest.derived import build_file, plan

    converted, prefetched = [], []
    process, plan_jobs = build_file._process_file, plan._prefetch_jobs

    def process_file(run, rp, rel):
        before = run.cache_restored, run.content_cache_restored
        result = process(run, rp, rel)
        if (run.cache_restored, run.content_cache_restored) == before:
            converted.append(Path(rel).name)
        return result

    def prefetch_jobs(*args, **kwargs):
        # 先読みの変換は子で動きうるため、親の処理件数だけでは無駄な変換を見落とす。
        jobs = plan_jobs(*args, **kwargs)
        prefetched.extend(Path(job.rel).name for job in jobs)
        return jobs

    monkeypatch.setattr(build_file, "_process_file", process_file)
    monkeypatch.setattr(plan, "_prefetch_jobs", prefetch_jobs)
    return converted, prefetched


def write_parts_table(root):
    """見出しと100行の部品表を parts.xlsx に書く。"""
    import openpyxl

    book = openpyxl.Workbook()
    book.active.append(["商品ID", "品名", "地域"])
    for i in range(100):
        book.active.append([f"X{i:03}", f"部品{i}", "東"])
    book.save(root / "parts.xlsx")
    book.close()


def use_ollama(monkeypatch, url, custom, sent):
    """Ollama の送信を差し替えて送った本文を sent に記録し、システム設定を返す。"""
    from sherpa import embed_config

    system = {"ollama_url": url, "ollama_allowlist": ["gpu.internal:7997"], "embed_provider": "ollama"}
    if custom:
        name = "qwen3-embedding:8b"
        system["model_catalog"] = {"ollama": {"embed": {"allowed": [name], "default": name}}}
        system["ollama_embed_dim"] = 1024
    monkeypatch.setattr(embed_config, "_ollama_dim_cache", {})
    monkeypatch.setattr(embed_config, "_ollama_dim_failed", {})

    def post(endpoint, headers, body, *args, **kwargs):
        assert endpoint == url + "/v1/embeddings"
        assert "dimensions" not in body
        if custom:
            assert body["model"] == name
        sent.extend(body["input"])
        return {"data": [{"index": i, "embedding": [0.5] * (4096 if custom else 4)} for i in range(len(body["input"]))]}

    monkeypatch.setattr(llm, "post_json", post)
    return system


def use_openai(monkeypatch, sent):
    """OpenAI の送信を差し替えて送った本文を sent に記録し、システム設定を返す。"""
    from sherpa import keys

    monkeypatch.setattr(keys, "resolve_api_key", lambda *a, **kw: "example")

    def cloud(endpoint, headers, body, *args, **kwargs):
        sent.extend(body["input"])
        return {"data": [{"index": i, "embedding": [0.5] * body["dimensions"]}
                         for i in range(len(body["input"]))]}

    monkeypatch.setattr(llm, "openai_post_json", cloud)
    return {"cloud_provider": "openai", "embed_dim": 64}


@pytest.fixture
def deferred(auth_disabled, monkeypatch, tmp_path, request):
    tables = request.param.startswith("table_")
    normal = request.param.startswith("normal_")
    corpus = request.param.startswith("normal_corpus_")
    target = request.param.removeprefix("normal_").removeprefix("table_").removeprefix("corpus_")
    provider = target.removesuffix("_dim")
    custom = provider != target
    world = "test_fill_" + uuid4().hex[:12]
    root = tmp_path / "docs"
    root.mkdir()
    samples = Path(__file__).resolve().parents[2] / "sherpa" / "office_samples"
    if not corpus:
        shutil.copyfile(samples / "shipping.docx", root / "shipping.docx")
    url = "https://gpu.internal:7997"
    model = "sample"
    system = {"ollama_allowlist": ["gpu.internal:7997"], "embed_provider": "ollama",
              "ai_registry": {url: {"name": "検索用", "kind": "infinity",
                                     "models": [{"name": model, "embed": True, "rerank": False}]}},
              "ai_assignments": {"embed": {"connection": url, "model": model}}}
    infinity = system
    if custom:
        infinity["infinity_embed_dim"] = 128
    sent = []
    if provider == "ollama":
        system = use_ollama(monkeypatch, url, custom, sent)
    if provider == "openai":
        system = use_openai(monkeypatch, sent)
    if tables:
        system["embed_table_max_rows"] = 50
        write_parts_table(root)
    if corpus:
        request.getfixturevalue("conversions")   # 初回登録の変換も数えるため、登録より先に仕掛ける
        for number in range(NOTE_COUNT):
            write_note(root, number)
    probes = list(embed_keep.REF_TEXTS) if provider == "infinity" else ["dimension probe"] if provider == "ollama" else []

    def send(request, timeout=None):
        assert request.full_url == url + "/embeddings"
        body = json.loads(request.data)
        assert body.get("dimensions") == (128 if custom else None)
        texts = body["input"]
        sent.extend(texts)
        rows = [{"index": i, "embedding": [0.5] * body.get("dimensions", 4)} for i in range(len(texts))]
        return io.BytesIO(json.dumps({"model": model, "data": rows}).encode())

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(llm, "urlopen_no_redirect", send)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    client = TestClient(api.app)

    def run(path, payload=None):
        response = client.post(path, json=payload)
        assert response.status_code in (200, 202), response.text
        assert drain_ingest_queue() == 1
        record = next(r for r in store.list_ingest_runs(world) if r["id"] == response.json()["run_id"])
        assert record["status"].startswith("auto_published"), record.get("extraction_snapshot", {}).get("flags")

    def select_infinity():
        system.update(infinity)
        system["ollama_embed_dim"] = 256

    try:
        run("/worlds" if normal else "/worlds?defer_embedding=true", {"path": str(root), "world_id": world})
        if not normal:
            assert sent == probes
        if custom:
            assert state.read(world)["live"]["settings"]["dimensions"] == (1024 if provider == "ollama" else 128)
        if tables:
            system["embed_table_max_rows"] = 20
        yield client, world, run, sent, probes, samples, root, select_infinity
    finally:
        data = state.read(world)
        if data:
            for slot in (data["live"], data["standby"]):
                if slot and slot["slot"] == "B":
                    runtime.delete(world, slot)
        if store.get_world(world):
            worlds.delete(world)
        state.clear(world, unregistered=True)


@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["infinity", "ollama", "openai", "ollama_dim", "infinity_dim"], indirect=True)
def test_defer_then_fill_after_addition(deferred):
    client, world, run, sent, probes, samples, root, _ = deferred
    before = store.get_world(world)
    count = indices.count(world)
    assert missing_vectors.count_missing_vectors(world) > 0
    shutil.copyfile(samples / "loan.pptx", root / "loan.pptx")
    estimate = client.post("/worlds/disk-estimate", json={"world_id": world, "fill_only": True}).json()
    assert estimate["missing"] == missing_vectors.count_missing_vectors(world)
    assert estimate["needs"]["es"] > 0 and estimate["needs"]["embed"] > 0
    assert sent == probes
    sent.clear()
    run(f"/worlds/{world}/refresh?embedding=fill&confirm_cost=true")
    assert any("重量区分" in text for text in sent)
    assert all("返却期限" not in text for text in sent)
    assert missing_vectors.count_missing_vectors(world) == 0
    assert indices.count(world) == count
    after = store.get_world(world)
    assert after["last_sig"] == before["last_sig"]
    assert after["last_manifest"] == before["last_manifest"]
    assert "loan.pptx" not in after["last_manifest"]
    run(f"/worlds/{world}/refresh?embedding=defer")
    assert "loan.pptx" in store.get_world(world)["last_manifest"]


@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["ollama", "ollama_dim"], indirect=True)
def test_switch_and_rollback_preserve_filled_index(deferred):
    client, world, run, *_, select_infinity = deferred
    run(f"/worlds/{world}/refresh?embedding=fill&confirm_cost=true")
    path = f"/admin/publication/{world}"

    def operate(action, **params):
        token = client.get(path).json()["token"]
        response = client.post(path, json={"action": action, "token": token, **params})
        assert response.status_code == 200, response.text
        return response.json()

    def check_live(name):
        view = operate("search", slot=name, query="重量区分")
        assert view["live"]["slot"] == name
        assert any("重量区分" in hit["text"] for hit in view["results"])
        with binding.select(world, state.read(world)["live"]):
            assert missing_vectors.count_missing_vectors(world) == 0
            assert indices._index_meta(world)["dim"] == view["live"]["dimensions"]
            index, = indices._alias_targets(world)
            return index

    original = check_live("A")
    select_infinity()
    built = operate("build")
    assert built["live"]["provider"] == "ollama" and built["standby"]["provider"] == "infinity"
    assert not built["blocked"]
    assert built["standby"]["slot"] == "B" and check_live("A") == original
    operate("switch", slot="B")
    second = check_live("B")
    assert second != original
    operate("switch", slot="A")
    assert check_live("A") == original
    with binding.select(world, state.read(world)["standby"]):
        assert indices._alias_targets(world) == [second]

@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["normal_infinity", "normal_ollama_dim", "normal_infinity_dim"], indirect=True)
def test_initial_registration_embeds_without_fill(deferred):
    _, world, _, sent, _, _, _, _ = deferred
    assert any("重量区分" in text for text in sent)
    assert indices.count(world) > 0
    assert missing_vectors.count_missing_vectors(world) == 0


@pytest.mark.slow
@pytest.mark.parametrize("deferred, dim", [("table_infinity", 4), ("table_ollama", 4),
                                           ("table_infinity_dim", 128), ("table_ollama_dim", 1024)],
                         indirect=["deferred"])
def test_table_rows_kept_after_setting_change_and_fill(deferred, dim):
    from sherpa.es import base

    _, world, run, sent, *_ = deferred
    live = state.read(world)["live"]
    assert live["settings"]["embed_table_max_rows"] == 50
    assert store.get_system_settings()["embed_table_max_rows"] == 20

    def groups():
        response = base._req("POST", f"/{base._index(world)}/_search",
                             {"size": 500, "_source": ["row_group", "doc_id", "chunk_id"]})
        rows = [hit["_source"] for hit in response["hits"]["hits"]]
        return [row["row_group"]["chunk_ids"] for row in rows
                if "row_group" in row and "parts.xlsx" in row["doc_id"]]

    original = groups()
    assert sorted(map(len, original)) == [50, 50]
    assert len(set().union(*original)) == 100
    sent.clear()
    run(f"/worlds/{world}/refresh?embedding=fill&confirm_cost=true")
    assert missing_vectors.count_missing_vectors(world) == 0
    assert sorted(groups()) == sorted(original)
    assert len([text for text in sent if "部品" in text]) == 2
    with binding.select(world, state.read(world)["live"]):
        assert indices._index_meta(world)["dim"] == dim


@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["normal_corpus_infinity"], indirect=True)
def test_refresh_embeds_only_changed_documents(deferred, conversions):
    from sherpa.es import base

    _, world, run, sent, probes, _, root, _ = deferred
    converted, prefetched = conversions
    expected = {f"note-{number:03}.docx": f"DELTA{number:03}A" for number in range(NOTE_COUNT)}
    assert len(expected) == 100
    assert sorted(path.name for path in root.iterdir()) == sorted(expected)

    def embedded():
        # 完全一致だけを除く。識別子の有無で選ぶと、無関係な資料の再送を見落とす。
        # 次元の測定は埋め込みを後回しにすると送られないため、後回しの期待値と共用する probes には足さない。
        fixed = {*probes, "dimension probe"}
        return [text for text in sent if text not in fixed]

    def check_index():
        """索引の資料と本文が expected と過不足なく一致することを確かめる。"""
        hits = base._req("POST", f"/{base._index(world)}/_search",
                         {"size": 500, "track_total_hits": True})["hits"]
        assert hits["total"]["value"] == len(hits["hits"])
        notes = []
        for row in (hit["_source"] for hit in hits["hits"]):
            name = re.search(r"note-\d{3}\.docx", row["doc_id"])
            assert name, row["doc_id"]
            notes.append((name.group(), sorted(set(NOTE_MARKER.findall(json.dumps(row, ensure_ascii=False))))))
        assert sorted(notes) == sorted((name, [marker]) for name, marker in expected.items())
        assert missing_vectors.count_missing_vectors(world) == 0

    def refresh(changed):
        for record in (sent, converted, prefetched):
            record.clear()
        run(f"/worlds/{world}/refresh")
        assert converted == changed
        assert set(prefetched) <= set(changed)
        assert [set(NOTE_MARKER.findall(text)) for text in embedded()] == [{expected[name]} for name in changed]
        check_index()

    first = [sorted(set(NOTE_MARKER.findall(text))) for text in embedded()]
    assert sorted(first) == sorted([marker] for marker in expected.values())
    assert sorted(converted) == sorted(expected)
    check_index()

    refresh([])

    name, marker = write_note(root, 42, "B")
    assert expected[name] != marker
    expected[name] = marker
    refresh([name])

    name, marker = write_note(root, NOTE_COUNT)
    assert name not in expected
    expected[name] = marker
    refresh([name])

    (root / "note-007.docx").unlink()
    del expected["note-007.docx"]
    refresh([])


@pytest.mark.slow
@pytest.mark.parametrize("deferred", ["normal_infinity"], indirect=True)
def test_default_row_groups_keep_each_row_source(deferred):
    """上限が未設定なら20行ずつ束ね、束ねても各行の出典位置と本文を索引から引ける。"""
    import openpyxl

    from sherpa import scope_sel
    from sherpa.es import base, search

    _, world, run, sent, _, _, root, _ = deferred
    assert "embed_table_max_rows" not in store.get_system_settings()
    # セルの行番号と重なる数字にすると、別の行に当たっても検索の誤りに気づけない。
    markers = [f"ZK{5000 + i}" for i in range(100)]
    find_markers = re.compile(r"ZK\d{4}").findall
    book = openpyxl.Workbook()
    book.active.append(["商品ID", "品名", "地域"])
    for i, marker in enumerate(markers):
        book.active.append([marker, f"部品{i}", "東"])
    book.save(root / "parts.xlsx")
    book.close()
    sent.clear()
    run(f"/worlds/{world}/refresh")
    assert missing_vectors.count_missing_vectors(world) == 0

    def sheet_rows(locator):
        return {int(number) for number in re.findall(r"\d+", locator["cell_range"])}

    response = base._req("POST", f"/{base._index(world)}/_search", {"size": 500, "track_total_hits": True})
    assert response["hits"]["total"]["value"] == len(response["hits"]["hits"])
    chunks = {}
    for row in (hit["_source"] for hit in response["hits"]["hits"]):
        if "parts.xlsx" in row["doc_id"] and find_markers(row["text"]):
            marker, = set(find_markers(row["text"]))
            assert marker not in chunks
            chunks[marker] = row
    assert sorted(chunks) == markers
    for i, marker in enumerate(markers):
        assert sheet_rows(chunks[marker]["locator"]) == {i + 2}, marker   # 1 行目は見出し
        assert f"部品{i}" in re.findall(r"部品\d+", chunks[marker]["text"])

    ids = [chunks[marker]["chunk_id"] for marker in markers]
    assert len(set(ids)) == 100
    starts = range(0, 100, 20)
    heads = [i for i, marker in enumerate(markers) if "row_group" in chunks[marker]]
    assert heads == list(starts)
    for start in starts:
        assert chunks[markers[start]]["row_group"]["chunk_ids"] == ids[start:start + 20]
        for marker in markers[start + 1:start + 20]:
            assert chunks[marker]["row_group_head_chunk_id"] == ids[start]
    embedded = [find_markers(text) for text in sent if find_markers(text)]
    assert sorted(embedded) == [markers[start:start + 20] for start in starts]

    sent.clear()
    for i in sorted({n for start in starts for n in (start, start + 19)}):
        hits, reason = search.search(world, markers[i], scope_paths=scope_sel.ALL, vector=False)
        assert reason is None and hits, markers[i]
        assert "parts.xlsx" in hits[0]["doc_id"]
        assert hits[0]["chunk_id"] == ids[i]
        assert sheet_rows(hits[0]["locator"]) == {i + 2}
    assert sent == []
