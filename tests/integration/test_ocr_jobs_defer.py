"""入力の多い資料の OCR を、少ない資料の後に読むこと。本物の DB で確かめる。"""
from __future__ import annotations

import uuid

import pytest

from sherpa import store
from sherpa.ingest import ocr_router
from sherpa.store import ocr_jobs, ocr_rush
from tests._replace_row import offline_row

PROFILE = "sha256:" + "e" * 64
HUGE, HEAVY = (minimum for minimum, _bands in ocr_jobs._HEAVY_INPUTS)


@pytest.fixture
def world():
    try:
        store.init_schema()
    except Exception as exc:
        pytest.skip(f"infra down: {exc}")
    name = "test-ocr-defer-" + uuid.uuid4().hex
    yield name
    ocr_jobs.purge_world(name, row=offline_row(name, kind="delete"))


def _manifest(rel: str, selected: int, *, excluded: int = 0, priority: int = ocr_router.SCAN_PAGE_PRIORITY):
    decisions = [ocr_router.OCRRouteDecision(
        route_input_id=f"{rel}#{index}", target_evidence_id=f"e{index}", input_kind="asset",
        status="selected" if index < selected else "excluded", reason_code="evidence_raster_asset",
        priority=priority if index < selected else 0, asset_sha256="sha256:" + "d" * 64,
        asset_rel_path="a.png", media_type="image/png",
    ) for index in range(selected + excluded)]
    return ocr_router.OCRRouteManifest(
        schema_version=ocr_router.OCR_ROUTE_SCHEMA_VERSION, router_profile=ocr_router.OCR_ROUTER_PROFILE,
        source_rel_path=rel, source_content_hash="sha256:" + "b" * 64, decisions=decisions,
        route_manifest_hash="sha256:" + "c" * 64,
    )


def _enqueue(world: str, manifest, bonus: int = 0) -> None:
    ocr_jobs.enqueue_manifest_jobs(world, manifest, engine_profile_hash=PROFILE, priority_bonus=bonus)


def _lease(world: str) -> dict | None:
    return ocr_jobs.lease_next("worker", lease_seconds=60, world=world, engine_profile_hash=PROFILE)


def _complete(job: dict) -> None:
    assert ocr_jobs.complete_job(
        job["id"], job["lease_token"], observation_set_hash="sha256:" + "f" * 64, result_payload={}) is not None


def _drain(world: str) -> list[str]:
    """待ちが無くなるまで取り出して完了し、取り出した順の資料を返す。"""
    order = []
    while (job := _lease(world)) is not None:
        order.append(job["source_rel_path"])
        _complete(job)
    return order


def _priorities(world: str, rel: str) -> set[int]:
    with ocr_jobs._connect() as connection:
        return {row["priority"] for row in connection.execute(
            "SELECT priority FROM ocr_jobs WHERE world=%s AND source_rel_path=%s", (world, rel)).fetchall()}


def test_smaller_documents_enqueued_later_are_read_first_and_every_document_finishes(world):
    _enqueue(world, _manifest("huge.pdf", HUGE), bonus=80)
    _enqueue(world, _manifest("heavy.pdf", HEAVY))
    first = _lease(world)                                   # 重い資料しか無ければ待たせない
    assert first["source_rel_path"] == "heavy.pdf"
    _enqueue(world, _manifest("small.docx", 2, priority=ocr_router.RASTER_PRIORITY_MAX))
    _complete(first)                                        # 読んでいる途中の仕事は、後から来た資料に取り上げられない

    # 全件の取り出しは遅いので、残りの重い資料は 2 件ずつにする
    with ocr_jobs._connect() as connection:
        connection.execute(
            "DELETE FROM ocr_jobs WHERE world=%s AND status='queued' AND source_rel_path<>'small.docx' "
            "AND split_part(route_input_id, '#', 2)::int NOT IN (1, 2)", (world,))
    assert _drain(world) == ["small.docx"] * 2 + ["heavy.pdf"] * 2 + ["huge.pdf"] * 2


def test_only_selected_inputs_count_and_the_threshold_is_inclusive(world):
    _enqueue(world, _manifest("below.pdf", HEAVY - 1, excluded=HUGE), bonus=30)
    _enqueue(world, _manifest("at.pdf", HEAVY), bonus=30)
    assert _priorities(world, "below.pdf") == {230}
    assert _priorities(world, "at.pdf") == {230 - ocr_jobs._BAND_WIDTH}


def test_priority_order_is_kept_among_heavy_documents(world):
    _enqueue(world, _manifest("plain.pdf", HEAVY))
    _enqueue(world, _manifest("preferred.pdf", HEAVY), bonus=50)
    assert _lease(world)["source_rel_path"] == "preferred.pdf"


def test_rushed_page_of_a_heavy_document_is_read_before_small_documents(world):
    manifest = _manifest("heavy.pdf", HEAVY)
    _enqueue(world, _manifest("small.pdf", 1))
    ocr_rush.request_rush(world, manifest, ["heavy.pdf#7"], engine_profile_hash=PROFILE, rush_seconds=60)
    _enqueue(world, manifest)
    assert _priorities(world, "heavy.pdf") == {200 - ocr_jobs._BAND_WIDTH}    # 急ぎが切れた後も後回しのまま
    assert [_lease(world)["route_input_id"] for _ in range(2)] == ["heavy.pdf#7", "small.pdf#0"]


def test_reexpansion_moves_a_document_when_its_weight_changes_and_never_lowers_it_otherwise(world):
    _enqueue(world, _manifest("a.pdf", 1), bonus=50)
    _enqueue(world, _manifest("a.pdf", HEAVY), bonus=50)
    assert _priorities(world, "a.pdf") == {250 - ocr_jobs._BAND_WIDTH}
    _enqueue(world, _manifest("a.pdf", HEAVY))
    assert _priorities(world, "a.pdf") == {250 - ocr_jobs._BAND_WIDTH}
    _enqueue(world, _manifest("a.pdf", 1))
    assert _priorities(world, "a.pdf") == {200}


def test_heavy_work_survives_a_stopped_worker_and_a_retry_without_overtaking_small_documents(world):
    _enqueue(world, _manifest("heavy.pdf", HEAVY))
    stopped = _lease(world)
    _enqueue(world, _manifest("small.pdf", 1))
    with ocr_jobs._connect() as connection:
        connection.execute("UPDATE ocr_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=%s", (stopped["id"],))
    small = _lease(world)
    assert small["source_rel_path"] == "small.pdf"
    with ocr_jobs._connect() as connection:
        connection.execute(
            "DELETE FROM ocr_jobs WHERE world=%s AND source_rel_path='heavy.pdf' AND id<>%s", (world, stopped["id"]))
    resumed = _lease(world)
    assert resumed["id"] == stopped["id"] and resumed["attempts"] == 2
    assert ocr_jobs.complete_job(
        stopped["id"], stopped["lease_token"], observation_set_hash="sha256:" + "f" * 64, result_payload={}) is None

    for job in (small, resumed):
        assert ocr_jobs.fail_job(
            job["id"], job["lease_token"], error_code="timeout", retryable=True, retry_delay_seconds=0)["status"] == "queued"
    assert _drain(world) == ["small.pdf", "heavy.pdf"]
