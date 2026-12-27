"""表の最大行数を公開先単位で固定する実装の合成回帰試験（DB不要）。"""
import asyncio

import pytest

from sherpa import table_rows
from sherpa.publication import binding

WORLD, OTHER, DEFAULT, TIMEOUT = "synthetic-world", "synthetic-other", 20, 2


def make_record(slot, rows=None):
    """rows が None なら、行数の項目を持たない旧設定の record を作る。"""
    settings = {} if rows is None else {"embed_table_max_rows": rows}
    return {"slot": slot, "settings": settings}


@pytest.mark.parametrize(("slot", "rows"), [("A", 1), ("B", 50)])
def test_scope_applies_only_to_selected_world(slot, rows):
    """スコープ内の対象 world だけに設定値が効き、別 world と外側は既定値になる。"""
    assert table_rows.for_world(WORLD) == DEFAULT
    with binding.select(WORLD, make_record(slot, rows)):
        assert table_rows.for_world(WORLD) == rows
        assert table_rows.for_world(OTHER) == DEFAULT
    assert table_rows.for_world(WORLD) == DEFAULT


def test_legacy_settings_use_default():
    """行数の項目がない旧設定では既定値を返す。"""
    with binding.select(WORLD, make_record("A")):
        assert table_rows.for_world(WORLD) == DEFAULT


def test_exception_restores_previous_state():
    """内側の例外で外側の値へ、外側の例外で既定値へ戻る。"""
    with pytest.raises(RuntimeError, match="outer"), binding.select(WORLD, make_record("A", 7)):
        with pytest.raises(RuntimeError, match="inner"), binding.select(WORLD, make_record("B", 33)):
            assert table_rows.for_world(WORLD) == 33
            raise RuntimeError("inner")
        assert table_rows.for_world(WORLD) == 7
        raise RuntimeError("outer")
    assert table_rows.for_world(WORLD) == DEFAULT


def test_concurrent_tasks_do_not_mix_slots():
    """同じ world の A・B が同時に有効でも混じらず、A の終了も B に影響しない。"""
    async def scenario():
        a_in, b_in, a_out = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def publish(slot, rows, entered, waits, left):
            with binding.select(WORLD, make_record(slot, rows)):
                entered.set()
                for event in waits:
                    await asyncio.wait_for(event.wait(), TIMEOUT)
                    assert table_rows.for_world(WORLD) == rows
            assert table_rows.for_world(WORLD) == DEFAULT
            left.set()

        await asyncio.gather(publish("A", 7, a_in, [b_in], a_out),
                             publish("B", 33, b_in, [a_in, a_out], asyncio.Event()))
        assert table_rows.for_world(WORLD) == DEFAULT

    asyncio.run(scenario())
