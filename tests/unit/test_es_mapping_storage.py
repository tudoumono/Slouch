"""索引の持ち方。検索に使わない欄は `_source` だけに持ち、使う欄は検索できるまま残す。"""
from __future__ import annotations

from sherpa.es import indices

STORED_ONLY = {"previous_chunk_id", "next_chunk_id", "logical_record_id", "section_path", "row_group_head_chunk_id"}


def test_unsearched_fields_are_stored_only_and_the_copy_is_compressed():
    body = indices._mapping(1024, "kuromoji")
    props = body["mappings"]["properties"]
    assert {k for k, v in props.items() if v.get("doc_values") is False} == STORED_ONLY
    assert all(props[k]["index"] is False for k in STORED_ONLY)
    assert body["settings"]["index"]["codec"] == "best_compression"
    assert indices._mapping(None, "standard")["settings"]["index"]["codec"] == "best_compression"
    assert body["mappings"]["_source"] == {"excludes": ["embedding"]}      # 欄そのものは `_source` に残る
