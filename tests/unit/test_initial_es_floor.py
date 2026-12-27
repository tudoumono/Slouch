"""初回の見積増分がゼロでも、索引を書き込む場合だけ空き下限を適用する。"""
import pytest

from sherpa import disk_estimate as de
from sherpa import es_publish
from sherpa.ingest import background, initial_space

TOTAL = 500 * de.GIB
AMPLE = 400 * de.GIB


def make_needs(**overrides):
    """指定した置き場だけに増分を持たせ、残りは 0 にする。"""
    return {**{p: 0 for p in de.PLACES}, **overrides}


def make_filesystems(es_free, *, shared_with=()):
    """ES と shared_with だけを同じ置き場にし、残りは空きの十分な別の置き場にする。"""
    fss = {}
    for i, place in enumerate(de.PLACES):
        if place == "es" or place in shared_with:
            fss[place] = de.Fs(("dev", "es"), es_free, TOTAL)
        else:
            fss[place] = de.Fs(("dev", i), AMPLE, TOTAL)
    return fss


def required_bytes(needs, shared_with):
    """ES の空き下限に、同じ置き場へ書き込む分を足した必要量を返す。"""
    return TOTAL // 10 + 1 + sum(needs[p] for p in shared_with)


@pytest.fixture
def register(monkeypatch):
    """見積もりと置き場だけを差し替え、初回登録の入口から判定までを通す。"""

    def run(needs, fss, *, empty=False):
        monkeypatch.setattr(de.disk_estimate_dim, "embed_dim", lambda world, *, probe: (1024, True))
        monkeypatch.setattr(de, "initial_cache_linked", lambda: False)

        def estimate(manifest, dim, *, linked, initial, measured, max_rows):
            assert initial is True
            assert max_rows == ("rows", "w"), "登録先の行数設定が見積もりへ渡っていない"
            return dict(needs)

        monkeypatch.setattr(initial_space.table_rows, "for_world", lambda world: ("rows", world))
        monkeypatch.setattr(de, "manifest_needs", estimate)
        monkeypatch.setattr(de, "registration_cache_needs", lambda needs, world, dim: needs)
        monkeypatch.setattr(de, "place_filesystems", lambda world: fss)
        initial_space.check_registration("w", {} if empty else {"a.zip": [1, 1, 12]})

    return run


# 同居する置き場に増分があっても、ES の下限が合算から落ちないことを併せて見る。
PLACEMENTS = pytest.mark.parametrize(
    ("needs", "shared_with"),
    [
        pytest.param(make_needs(), (), id="es-only"),
        pytest.param(make_needs(derived=de.GIB), (), id="derived-on-other-fs"),
        pytest.param(make_needs(derived=de.GIB), ("derived",), id="derived-on-same-fs"),
    ],
)


@PLACEMENTS
def test_initial_zero_es_growth_stops_one_byte_below_floor(register, needs, shared_with):
    """初回は ES の増分が 0 でも、下限に 1 バイト足りなければ停止する。"""
    required = required_bytes(needs, shared_with)
    free = required - 1

    with pytest.raises(background.LowDiskStop) as caught:
        register(needs, make_filesystems(free, shared_with=shared_with))

    places = ",".join(p for p in de.PLACES if p == "es" or p in shared_with)
    reasons = [flag["reason"] for flag in background.stop_record(caught.value)["flags"]]
    assert f"initial_space:{required}:{free}:0:{places}" in reasons, "停止理由に ES の不足が記録されていない"


@PLACEMENTS
def test_initial_zero_es_growth_continues_at_exact_floor(register, needs, shared_with):
    """初回でも、空きが下限ちょうどなら停止せずに続行する。"""
    required = required_bytes(needs, shared_with)

    register(needs, make_filesystems(required, shared_with=shared_with))


@pytest.mark.parametrize("below", ["one-byte", "empty"])
def test_update_without_changes_is_not_stopped(below):
    """通常の更新で差分がなければ、ES へ書き込まないため下限を割っていても止めない。"""
    es_free = es_publish.MIN_FREE_BYTES - 1 if below == "one-byte" else 0

    report = de.assess(make_needs(), make_filesystems(es_free))

    assert report["status"] == "ok", "差分のない更新が空き不足と判定された"
    assert report["lines"] == [], "書き込みのない置き場が判定対象に含まれている"


def test_same_shortage_depends_only_on_es_write():
    """同じ空き不足でも、ES へ書き込むかどうかだけで判定が分かれる。"""
    # 差分なしの試験が、単に空きが足りていて通っただけではないことを保証する。
    needs = make_needs()
    fss = make_filesystems(es_publish.MIN_FREE_BYTES - 1)

    assert de.assess(needs, fss, es_write=False)["status"] == "ok"

    report = de.assess(needs, fss, es_write=True)
    assert report["status"] == "short", "ES へ書き込むのに下限割れが見逃された"
    assert [line["places"] for line in report["lines"]] == [["es"]]
    assert report["lines"][0]["need_bytes"] == es_publish.MIN_FREE_BYTES


def test_empty_manifest(register):
    register(make_needs(), make_filesystems(0), empty=True)


def test_unspecified_es_growth():
    assert de.assess({}, make_filesystems(0), es_write=True)["status"] == "short"


def filesystems_with_es_total(es_free, es_total):
    """ES の置き場だけ空きと総量を差し替え、残りは空きの十分な別の置き場のままにする。"""
    return {**make_filesystems(es_free), "es": de.Fs(("dev", "es"), es_free, es_total)}


# 小容量は 10GiB の下限、中間は総量の 10%+1 バイト、大容量は 150GiB の上限、総量不明は従来の下限になる。
ES_CAPACITIES = pytest.mark.parametrize(
    ("es_total", "reserve"),
    [
        pytest.param(50 * de.GIB, 10 * de.GIB, id="small-uses-minimum"),
        # 総量の 10% が下限と同じ値になり、1 バイトの上乗せだけが効く境目。
        pytest.param(100 * de.GIB, 10 * de.GIB + 1, id="ratio-just-exceeds-minimum"),
        pytest.param(1000 * de.GIB, 100 * de.GIB + 1, id="middle-uses-ratio"),
        # 総量の 10% が上限と同じ値になり、1 バイトの上乗せが上限で切り捨てられる境目。
        pytest.param(1500 * de.GIB, 150 * de.GIB, id="ratio-reaches-cap"),
        pytest.param(4000 * de.GIB, 150 * de.GIB, id="large-uses-cap"),
        pytest.param(None, es_publish.MIN_FREE_BYTES, id="unknown-total-uses-minimum"),
    ],
)


@ES_CAPACITIES
def test_registration_reserve_follows_es_capacity(register, es_total, reserve):
    """初回登録は総量に応じた確保分を境に、1 バイト不足なら停止し、ちょうどなら続行する。"""
    free = reserve - 1

    with pytest.raises(background.LowDiskStop) as caught:
        register(make_needs(), filesystems_with_es_total(free, es_total))

    reasons = [flag["reason"] for flag in background.stop_record(caught.value)["flags"]]
    assert f"initial_space:{reserve}:{free}:0:es" in reasons, "停止理由に総量に応じた確保分が記録されていない"

    register(make_needs(), filesystems_with_es_total(reserve, es_total))


@ES_CAPACITIES
def test_update_reserve_ignores_es_capacity(es_total, reserve):
    """更新の確保分は総量によらず、従来の下限のまま変わらない。"""
    floor = es_publish.MIN_FREE_BYTES

    short = de.assess(make_needs(), filesystems_with_es_total(floor - 1, es_total), es_write=True)
    exact = de.assess(make_needs(), filesystems_with_es_total(floor, es_total), es_write=True)

    assert short["status"] == "short", "更新で従来の下限割れが見逃された"
    assert exact["status"] != "short", "更新に初回登録用の確保分が適用されている"
    needed = [line["need_bytes"] for line in short["lines"] + exact["lines"]]
    assert needed == [floor, floor], "更新の必要量が従来の下限から変わっている"


def test_registration_with_headroom_above_cap():
    fss = filesystems_with_es_total(1000 * de.GIB, 10 * 1024 * de.GIB)
    needs = make_needs(es=100 * de.GIB)
    assert de.assess(needs, fss, registration=True)["status"] == "ok"
    assert de.assess(needs, fss)["status"] == "tight"
