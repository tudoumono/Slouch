"""公開先ごとに、索引と変換後の容量計算で同じ行を束ねる。"""
import json

from sherpa.es import doc_chunks, initial_volume, search
from sherpa.publication import binding


def _write_table(root, rows):
    chunks = [{"source_rel_path": "a.xlsx", "chunk_id": f"r{i}", "content_type": "table_record",
               "record_identity_values_exact": [f"key-{i}"],
               "parent_id": table, "body": body, "citations": [{"locator": {"cell_range": f"A{i}"}}]}
              for i, (table, body) in enumerate(rows, 1)]
    (root / "a.xlsx.rag_chunks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in chunks), encoding="utf-8")
    (root / "a.xlsx.rag.md").write_text(
        "".join(f"<!-- chunk:{row['chunk_id']} -->\n{row['body']}\n\n" for row in chunks), encoding="utf-8")


def _heads(root, settings):
    args = ("sample", {"name": "a.xlsx"}, root, frozenset({".xlsx"}))
    with binding.select("sample", {"slot": "A", "settings": settings}):
        records, reason = doc_chunks._iter_doc_chunk_records(*args)
        assert reason is None
        entries = list(records)
        heads = [(body, text) for _, body, text, skip in entries if not skip]
        stats, inputs = [0, 0], []
        assert initial_volume._measure(*args, "xlsx", stats, inputs.append)
        assert stats[1] == len(heads)
        assert inputs == [text for _, text in heads]
    assert [body["locator"]["cell_range"] for _, body, _, _ in entries] == [f"A{i}" for i in range(1, 101)]
    return heads


def test_group_limit_applies_to_index_and_capacity(tmp_path):
    _write_table(tmp_path, [("one", f"列: {i}") for i in range(100)])
    assert len(_heads(tmp_path, {})) == 5
    heads = _heads(tmp_path, {"embed_table_max_rows": 50})
    assert len(heads) == 2
    hit = search._as_row_group_hit({}, heads[1][0], exact=["key-100"])
    assert hit["row_group_chunk_ids"] == [f"r{i}" for i in range(51, 101)]
    assert hit["row_group_exact_chunk_ids"] == ["r100"]


def test_group_limit_still_respects_table_and_byte_boundaries(tmp_path):
    wide = "\n".join(f"列{i}: " + "あ" * 32 for i in range(5))
    _write_table(tmp_path, [("one", "列: 短い")] * 10 + [("two", wide)] * 90)
    heads = _heads(tmp_path, {"embed_table_max_rows": 50})
    assert heads[0][0]["row_group"]["rows"] == 10
    assert 20 < heads[1][0]["row_group"]["rows"] < 50
    assert all(len(text.encode("utf-8")) <= 7600 for _, text in heads)


def test_registration_rechecks_rows_after_preview(monkeypatch, tmp_path):
    import pytest

    from sherpa import disk_estimate, es_publish, store
    from sherpa.ingest import background

    _write_table(tmp_path, [("one", f"列: {i}") for i in range(100)])
    system = {"embed_table_max_rows": 50}
    monkeypatch.setattr(store, "get_system_settings", lambda: dict(system))
    previous = disk_estimate._job_key("sample", None)
    system["embed_table_max_rows"] = 20
    assert disk_estimate._job_key("sample", None) != previous

    manifest = {"a.xlsx": (0, 0, 1)}
    fs = disk_estimate.Fs(("test",), es_publish.MIN_FREE_BYTES + 280_000)
    monkeypatch.setattr(disk_estimate, "place_filesystems", lambda _: {"es": fs, "embed": fs})
    monkeypatch.setattr(disk_estimate, "_uses_large_cache_pages", lambda _: True)
    monkeypatch.setattr(es_publish.indices, "_es_free_bytes", lambda: fs.free)

    def check(settings):
        estimate = es_publish.RebuildEstimate("sample", manifest, initial=True)
        with binding.select("sample", {"slot": "A", "settings": settings}), es_publish.watch_rebuild(estimate):
            es_publish.check_staged_volume("sample", {"dim": 1024}, [{"name": "a.xlsx"}],
                                           tmp_path, frozenset({".xlsx"}))

    # 100 行の索引に加えて 2 本なら入るが 5 本は入らない。
    check({"embed_table_max_rows": 50})
    with pytest.raises(background.LowDiskStop):
        check(system)
