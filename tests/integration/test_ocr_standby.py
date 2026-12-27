"""待機側の展開の巻き戻し。有効な lease を奪わないことと、繰り返しても結果が同じことを、合成した run で確かめる。"""
from __future__ import annotations

import uuid

import pytest

from sherpa import store
from sherpa.store import ocr_jobs, ocr_refresh_runs, ocr_standby
from tests._replace_row import offline_row

_GENERATION = "a" * 64
_PROFILE = "sha256:" + "e" * 64
_CURSOR = "sub/a.xlsx.ocr_route.json"
_COUNTERS = ("manifests_processed", "selected_count", "excluded_count", "failed_binding_count", "jobs_enqueued")


@pytest.fixture
def world():
    try:
        store.init_schema()
    except Exception as exc:
        pytest.skip(f"infra down: {exc}")
    name = "test-ocr-standby-" + uuid.uuid4().hex
    try:
        yield name
    finally:
        ocr_jobs.purge_world(name, row=offline_row(name, kind="delete"))


def _rows(world: str) -> list[dict]:
    with ocr_jobs._connect() as connection:
        return connection.execute("SELECT * FROM ocr_refresh_runs WHERE world=%s ORDER BY id", (world,)).fetchall()


def _lease_and_progress(world: str) -> dict:
    ocr_refresh_runs.enqueue_refresh_run(world, _GENERATION, _PROFILE)
    leased = ocr_refresh_runs.lease_refresh_run("worker-a", lease_seconds=60, world=world)
    assert leased is not None
    assert _progress(leased)
    return leased


def _progress(leased: dict) -> bool:
    return ocr_refresh_runs.update_refresh_run_progress(
        leased["id"], leased["lease_token"], cursor_rel_path=_CURSOR,
        selected_delta=2, excluded_delta=1, failed_binding_delta=1, jobs_delta=2, lease_seconds=60,
    )


def _rewind(world: str) -> bool:
    return ocr_standby.rewind_idle_refresh_run(world, _GENERATION, _PROFILE)


def _assert_at_start(row: dict) -> None:
    assert row["status"] == "queued" and row["attempts"] == 0
    assert all(row[name] == 0 for name in _COUNTERS)
    assert all(row[name] is None for name in (
        "cursor_rel_path", "lease_owner", "lease_token", "lease_expires_at", "error_code", "error_detail", "finished_at"))


def test_live_lease_is_untouched_and_its_worker_can_finish(world):
    leased = _lease_and_progress(world)
    before = _rows(world)

    assert _rewind(world) is False
    assert _rewind(world) is False

    assert _rows(world) == before
    assert _progress(leased)
    assert ocr_refresh_runs.complete_refresh_run(leased["id"], leased["lease_token"])["status"] == "completed"


def test_expired_lease_is_rewound_and_the_old_token_is_rejected(world):
    leased = _lease_and_progress(world)
    with ocr_jobs._connect() as connection:                 # 再試行を使い切っていても、先頭から取り直せる
        connection.execute(
            "UPDATE ocr_refresh_runs SET attempts=max_attempts, lease_expires_at=now()-interval '1 second' WHERE id=%s",
            (leased["id"],))

    assert _rewind(world) is True

    (row,) = _rows(world)
    assert row["id"] == leased["id"]
    _assert_at_start(row)
    assert not _progress(leased)
    again = ocr_refresh_runs.lease_refresh_run("worker-b", lease_seconds=60, world=world)
    assert again["id"] == leased["id"] and again["attempts"] == 1 and again["cursor_rel_path"] is None


def test_repeated_rewind_of_a_paused_run_keeps_one_row_at_the_start(world):
    leased = _lease_and_progress(world)
    paused = ocr_refresh_runs.pause_refresh_run(
        leased["id"], leased["lease_token"], error_code="ocr_stopping", error_detail="switched off")
    assert paused["cursor_rel_path"] == _CURSOR

    snapshots = []
    for _ in range(3):
        assert _rewind(world) is True
        (row,) = _rows(world)
        _assert_at_start(row)
        snapshots.append({key: value for key, value in row.items() if key != "updated_at"})

    assert snapshots[0]["id"] == leased["id"]
    assert snapshots[0] == snapshots[1] == snapshots[2]


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_finished_run_is_untouched(world, status):
    leased = _lease_and_progress(world)
    if status == "completed":
        ended = ocr_refresh_runs.complete_refresh_run(leased["id"], leased["lease_token"])
    elif status == "failed":
        ended = ocr_refresh_runs.fail_refresh_run(
            leased["id"], leased["lease_token"], error_code="broken", retryable=False)
    else:
        ended = ocr_refresh_runs.mark_refresh_run_stale(leased["id"], leased["lease_token"])
    assert ended["status"] == status
    before = _rows(world)

    assert _rewind(world) is False
    assert _rows(world) == before


def test_missing_run_is_not_created_and_other_generation_is_untouched(world):
    ocr_refresh_runs.enqueue_refresh_run(world, "b" * 64, _PROFILE)
    before = _rows(world)

    assert _rewind(world) is False
    assert _rows(world) == before


def test_invalid_generation_is_rejected(world):
    with pytest.raises(ValueError, match="invalid canonical generation id"):
        ocr_standby.rewind_idle_refresh_run(world, "not-a-generation", _PROFILE)
