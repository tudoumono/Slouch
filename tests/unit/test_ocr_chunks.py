"""公開済みの OCR の結果からの検索用の断片: 出典・分割・除外・未完了・確認の失敗（DB は使わず、合成の文書で確かめる）。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from sherpa import path_rules, worlds
from sherpa.ingest import ai_observation, evidence_ir as IR, ocr_chunks, ocr_router, ocr_text
from sherpa.store import ocr_documents


_WORLD = "synthetic"
_REL = "手順書/操作.pdf"
_PROFILE = "sha256:" + "e" * 64
_SOURCE = b"synthetic original"


def _sha(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _asset(name: str) -> str:
    return _sha(name.encode())


def _ir(source: bytes, images: dict[str, tuple[int, str]]) -> IR.EvidenceIR:
    """`images` は 要素 ID -> (ページ, 画像の名前)。1〜3 ページの page 要素も入れる。"""
    specs = [(f"page{page}", "page", page, {}) for page in (1, 2, 3)]
    specs += [(key, "picture", page, {"asset_sha256": _asset(name)}) for key, (page, name) in images.items()]
    elements, coverage = [], []
    for order, (element_id, kind, page, extension) in enumerate(specs):
        locator = IR.Locator(part="document.pdf", page=page, object_id=element_id)
        coverage_id = IR.make_coverage_id("element", kind, locator)
        elements.append(IR.EvidenceElement(
            element_id=element_id, type=kind, parent_id=None, order=order, value=None, locator=locator,
            coverage_id=coverage_id, extension=extension))
        coverage.append(IR.CoverageItem(
            coverage_id=coverage_id, scope="element", detected_kind=kind, locator=locator, status="metadata_only",
            content_basis="pixel_only", reason_code="image_content_uninterpreted", parser_id="test", detail={}))
    return IR.EvidenceIR(
        schema_version=IR.EVIDENCE_IR_SCHEMA_VERSION, parser_profile=IR.EVIDENCE_PARSER_PROFILE,
        source=IR.EvidenceSource(file_type="pdf", content_hash=_sha(source)), elements=elements, coverage=coverage)


def _observations(route_id: str, texts) -> list[dict]:
    return [{"input_id": route_id, "kind": "ocr_text", "confidence": 0.9,
             **(text if isinstance(text, dict) else {"text": text})} for text in texts]


def _row(ir: IR.EvidenceIR, target: str, page: int, texts, *, name: str | None = None) -> dict:
    """成功した仕事の行。`name` があれば貼られた画像、無ければページの描画。"""
    route_id = "route-" + target
    render = None if name else {**ocr_router.PAGE_RENDER_PROFILE, "page_1_based": page}
    kind = "asset" if name else "page_render"
    decision = ocr_router.OCRRouteDecision(
        route_input_id=route_id, target_evidence_id=target, input_kind=kind, status="selected", reason_code="test",
        priority=100, asset_sha256=_asset(name) if name else None, asset_rel_path=name, media_type="image/png",
        page_render=render, detail={"page": page}, location={"page": page})
    result = ai_observation.build(
        ir=ir, provider="paddleocr", model="m", execution_mode="local", prompt_schema_version="v1",
        preprocessing_profile="p", raw_response=route_id,
        inputs=[{"input_id": route_id, "target_evidence_id": target, "media_type": "image/png", "input_kind": kind,
                 "asset_sha256": _asset(name or f"render-{page}"), "render_profile": render}],
        observations=_observations(route_id, texts))
    return {"id": page, "route_input": asdict(decision), "result_observation_set_hash": result.observation_set_hash,
            "result_payload": json.loads(ai_observation.to_json_str(result))}


class _Document:
    """原本・証跡・公開の記録がそろった合成の文書。試験ごとに一部だけを崩す。"""

    def __init__(self, root):
        self.source = root / "source" / _REL
        self.evidence = root / "derived" / "ir" / (_REL + ".evidence.json")
        self.source.parent.mkdir(parents=True)
        self.evidence.parent.mkdir(parents=True)
        self.source.write_bytes(_SOURCE)
        self.rows: list[dict] = []
        self.later_states: list[dict | None] = []
        self.reads = 0
        self.publish({"pic1": (1, "a.png")}, [("pic1", 1, ["顧客情報変更", "保存"], "a.png"), ("page2", 2, ["二枚目の画面"], None)])

    def publish(self, images, specs) -> None:
        ir = _ir(_SOURCE, images)
        self.evidence.write_text(IR.to_json_str(ir), encoding="utf-8")
        self.rows = [_row(ir, target, page, texts, name=name) for target, page, texts, name in specs]
        self.state = {
            "source_rel_path": _REL, "change_seq": 3, "published_seq": 3, "engine_profile_hash": _PROFILE,
            "source_content_hash": _sha(_SOURCE), "published_hash": ocr_text.publication_hash(self.rows)}

    def publication_state(self, _world, _rel):
        self.reads += 1
        if self.reads > 1 and self.later_states:
            return self.later_states[0]
        return self.state

    def publication_material(self, _world, _rel, *, engine_profile_hash):
        assert engine_profile_hash == _PROFILE
        return {**self.state, "failed_inputs": 0, "rows": self.rows}

    def chunks(self, **kwargs) -> list[dict]:
        return ocr_chunks.build_chunks(_WORLD, _REL, **kwargs)


@pytest.fixture
def document(tmp_path, monkeypatch):
    made = _Document(tmp_path)
    monkeypatch.setattr(worlds, "world_dir", lambda _world: tmp_path / "source")
    monkeypatch.setattr(worlds, "derived_dir", lambda _world: tmp_path / "derived")
    monkeypatch.setattr(path_rules, "rules_for", lambda _world: SimpleNamespace(excluded=lambda _rel: False))
    monkeypatch.setattr(ocr_documents, "publication_state", made.publication_state)
    monkeypatch.setattr(ocr_documents, "publication_material", made.publication_material)
    return made


def _reason(document) -> str:
    with pytest.raises(ocr_chunks.OCRChunkVerificationError) as caught:
        document.chunks()
    assert "顧客情報変更" not in str(caught.value) and _REL not in str(caught.value)
    return caught.value.reason


def test_each_page_and_image_becomes_a_chunk_with_its_origin(document):
    before = document.source.stat()
    chunks = document.chunks()
    assert [(c["text"], c["page"], c["image"]) for c in chunks] == [
        ("顧客情報変更\n保存", 1, "a.png"), ("二枚目の画面", 2, None)]
    assert all(set(c) == {"text", "page", "image", "chunk_id", "publication_hash"} for c in chunks)
    assert {c["publication_hash"] for c in chunks} == {document.state["published_hash"]}
    after = document.source.stat()
    assert document.source.read_bytes() == _SOURCE
    assert (after.st_mtime_ns, after.st_mode) == (before.st_mtime_ns, before.st_mode)


def test_chunk_ids_do_not_depend_on_row_order_or_on_other_images(document):
    first = document.chunks()
    assert len({c["chunk_id"] for c in first}) == 2
    document.rows.reverse()
    assert document.chunks() == first

    document.publish({"pic1": (1, "a.png")}, [
        ("pic1", 1, ["顧客情報変更", "保存"], "a.png"), ("page2", 2, ["読み直した画面"], None)])
    second = document.chunks()
    assert second[0]["chunk_id"] == first[0]["chunk_id"]
    assert second[1]["chunk_id"] != first[1]["chunk_id"]


def test_long_text_is_split_without_losing_characters(document):
    limit = ocr_chunks.CHUNK_MAX_CHARS
    lines = [f"{number:04d}" + "あ" * 96 for number in range(25)] + ["い" * (limit * 2 + 5)]
    document.publish({}, [("page1", 1, lines, None)])
    chunks = document.chunks()
    assert len(chunks) > 3 and all(0 < len(c["text"]) <= limit for c in chunks)
    assert "".join(c["text"] for c in chunks).replace("\n", "") == "".join(lines)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks) and {c["page"] for c in chunks} == {1}


def test_same_image_with_the_same_text_is_returned_once_at_its_first_page(document):
    document.publish({"late": (3, "logo.png"), "early": (1, "logo.png")}, [
        ("late", 3, ["社名"], "logo.png"), ("early", 1, ["社名"], "logo.png")])
    assert [(c["text"], c["page"], c["image"]) for c in document.chunks()] == [("社名", 1, "logo.png")]


def test_only_searchable_recognized_characters_are_used(document):
    document.publish({}, [
        ("page1", 1, ["画面\n \n保存", {"text": "検索しない文字", "searchable": False},
                      {"text": "モデルの要約", "kind": "summary"}], None),
        ("page2", 2, ["———", "・・・"], None),
        ("page3", 3, [], None)])
    assert [(c["text"], c["page"]) for c in document.chunks()] == [("画面\n保存", 1)]


def test_text_identical_to_the_body_is_dropped_but_partial_overlap_is_kept(document):
    assert [c["page"] for c in document.chunks(body_texts=iter(["  顧客情報変更  \n\n保存\n"]))] == [2]
    assert [c["page"] for c in document.chunks(body_texts=["顧客情報変更\n保存\n続き", "保存"])] == [1, 2]


def test_long_image_identical_to_the_body_is_dropped_as_a_whole(document):
    lines = [f"{number:04d}" + "あ" * 96 for number in range(25)]
    document.publish({}, [("page1", 1, lines, None)])
    assert len(document.chunks()) > 1
    assert document.chunks(body_texts=["\n".join(lines)]) == []


def test_body_texts_given_as_one_string_is_rejected(document):
    with pytest.raises(TypeError):
        document.chunks(body_texts="顧客情報変更")


@pytest.mark.parametrize("texts", [
    ["-----BEGIN RSA PRIVATE KEY-----", "MIIEabc"], ["BEGIN OPENSSH PRIVATE", "KEY", "b3BlbnNz"], ["PRIVATE KEY-----"]])
def test_image_showing_a_private_key_is_dropped_as_a_whole(document, texts):
    document.publish({}, [("page1", 1, texts, None), ("page2", 2, ["二枚目の画面"], None)])
    assert [c["text"] for c in document.chunks()] == ["二枚目の画面"]


def test_sensitive_name_and_excluded_document_are_empty_without_reading_results(document, monkeypatch):
    assert ocr_chunks.build_chunks(_WORLD, "docs/credentials.pdf") == []
    monkeypatch.setattr(path_rules, "rules_for", lambda _world: SimpleNamespace(excluded=lambda rel: rel == _REL))
    assert document.chunks() == []
    assert document.reads == 0


@pytest.mark.parametrize("rel", ["../outside.pdf", "/etc/hosts", ""])
def test_path_outside_the_world_is_rejected(document, rel):
    with pytest.raises(ValueError):
        ocr_chunks.build_chunks(_WORLD, rel)


@pytest.mark.parametrize("change", [None, {"published_seq": None}, {"change_seq": 4}, {"published_hash": None}])
def test_unfinished_document_is_empty(document, change):
    document.state = None if change is None else {**document.state, **change}
    assert document.chunks() == []


def test_new_content_waiting_for_ocr_is_empty(document):
    """原本と証跡が新しい中身でそろい、OCR の公開だけが前の中身なら、前の文字は返さない。"""
    changed = b"changed original"
    document.source.write_bytes(changed)
    document.evidence.write_text(IR.to_json_str(_ir(changed, {})), encoding="utf-8")
    assert document.chunks() == []


def test_published_document_without_results_is_empty(document):
    document.publish({}, [])
    assert document.chunks() == []


def test_changed_missing_or_linked_source_is_an_error(document):
    document.source.write_bytes(b"changed only the original")
    assert _reason(document) == "source_content_mismatch"
    document.source.unlink()
    assert _reason(document) == "source_unavailable"
    real = document.source.with_name("real.pdf")
    real.write_bytes(_SOURCE)
    document.source.symlink_to(real)
    assert _reason(document) == "source_unavailable"


def test_unregistered_source_root_is_an_error(document, monkeypatch):
    monkeypatch.setattr(worlds, "world_dir", lambda _world: None)
    assert _reason(document) == "source_unavailable"


def test_broken_or_missing_evidence_is_an_error(document):
    document.evidence.write_text("{", encoding="utf-8")
    assert _reason(document) == "evidence_unreadable"
    document.evidence.unlink()
    assert _reason(document) == "evidence_unavailable"


def test_tampered_results_are_errors(document):
    document.rows[0]["result_payload"]["observations"][0]["text"] = "書き換え"
    assert _reason(document) == "observation_mismatch"
    document.rows.pop()
    assert _reason(document) == "publication_hash_mismatch"


@pytest.mark.parametrize("change", [{"route_input_id": "other"}, {"asset_sha256": _asset("other.png")}])
def test_origin_that_does_not_match_the_read_image_is_an_error(document, change):
    document.rows[0]["route_input"].update(change)
    assert _reason(document) == "route_mismatch"


def test_publication_replaced_while_checking_is_an_error(document):
    document.later_states = [{**document.state, "change_seq": 4, "published_seq": 4, "published_hash": _sha(b"new")}]
    assert _reason(document) == "publication_changed"


def test_publication_withdrawn_while_checking_is_empty(document):
    document.later_states = [{**document.state, "change_seq": 4}]
    assert document.chunks() == []
    document.reads = 0
    document.rows.pop()
    assert document.chunks() == []
