"""容量不足で止まった初回の取り込みを、表をまとめる行数と埋め込みの次元を替えて再開したときの追加容量を見積もる。
原本と前の回の結果を読むだけで、埋め込み先には送らない。確かめられない数値は 0 にせず None で返す。
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .. import disk_estimate, embed_config, worlds
from ..publication import binding, state
from . import background, initial_space, prescan, saved_work, source_scan

_log = logging.getLogger("sherpa.ingest.convert")

_STANDARD = tuple(product((20, 50), (256, 128)))
# 空きが分からなければ再開を勧めない置き場。ほかの置き場は、分かっているディスクに同居する場合まで確かめて警告に留める。
_REQUIRED = frozenset({"derived", "embed", "es"})


class _Unknown(Exception):
    """見積もれない理由（画面にそのまま出す）。"""


@dataclass(frozen=True)
class Source:
    """原本の走査から、再開の確認に要る分だけを写したもの。ファイルの列挙は持たないので、取り込みの走査の代わりには使えない。"""
    sig: str | None
    manifest: dict | None
    complete: bool
    root: Path | None   # 実際に歩いた場所の実体。歩けていなければ None

    @classmethod
    def of(cls, found) -> Source:
        """`source_scan.world_state` の結果から作る。走査の結果が添えられていなければ、読み切れていないものとして扱う。"""
        walk = getattr(found.scan, "walk", None)
        if walk is None:
            return cls(found[0], found[1], False, None)
        return cls(found[0], found[1], walk.complete, walk.root_resolved if walk.walked else None)


@dataclass
class _Survey:
    """全部の条件で共有する、1 回だけ調べた結果。"""
    world: str
    record: dict
    manifest: dict
    pending: dict
    measured: dict
    linked: bool
    fss: dict
    work: saved_work.SavedWork
    embedding: bool
    notes: list
    reused: frozenset   # 展開し直さない書庫（`manifest` では 0 バイト）


def options(world: str, *, rows: int, dim: int, requested_rows: int | None = None,
            requested_dim: int | None = None, source: Source | None = None,
            selected: tuple[int, int] | None = None) -> list[dict]:
    """今の設定・標準の 4 通り・指定した条件の順（重複は除く）に、再開したときの追加容量を返す。
    バイト数は、今の状態から増える量を、余裕が最も少ない保存先 1 つについて示す。`margin_bytes` は途中で止めないための空きを引いた残り。
    `source`＝同じ要求の中で得た走査の結果。無ければここで歩く。要求をまたいで渡さない。
    `selected`＝`(行数, 次元)`。その条件だけを照合して返す。上の並びに無い条件なら、何も調べずに空で返す。
    """
    choices = _choices(rows, dim, requested_rows, requested_dim)
    if selected is not None:
        choices = [choice for choice in choices if choice == selected]
        if not choices:
            return []
    try:
        record = binding.current(world) or (state.read(world) or {}).get("live")
        if not record:
            raise _Unknown("登録時の設定を確認できません")
        with binding.select(world, record):
            return _estimate(world, record, choices, dim, source)
    except _Unknown as exc:
        reason = str(exc)
    except background.StopRequested:   # 空き不足の拒否に替えると、起動時に自動で再開されない
        raise
    except Exception:
        _log.warning("再開の容量を見積もれません: world=%s", world, exc_info=True)
        reason = "再開に必要な容量を確認できませんでした"
    return [_result(n, d, [reason]) for n, d in choices]


def _choices(rows, dim, requested_rows, requested_dim) -> list[tuple]:
    found = [(rows, dim), *_STANDARD]
    if requested_rows is not None or requested_dim is not None:
        found.append((rows if requested_rows is None else requested_rows, dim if requested_dim is None else requested_dim))
    return list(dict.fromkeys(found))


def _usable(rows, dim, embedding) -> bool:
    if type(rows) is not int or not embed_config.EMBED_TABLE_MAX_ROWS_MIN <= rows <= embed_config.EMBED_TABLE_MAX_ROWS_MAX:
        return False
    return not embedding or (type(dim) is int and 0 < dim <= embed_config.EMBED_DIM_MAX)


def _result(rows, dim, warnings, **known) -> dict:
    return {"rows": rows, "dim": dim, "inputs": None, "reused": None, "recompute": None, "peak_bytes": None,
            "final_bytes": None, "free_bytes": None, "margin_bytes": None, "allowed": False, **known, "warnings": warnings}


def _scan(world, source: Source | None = None) -> tuple[Path, dict]:
    """原本の場所と明細。`source` があれば歩き直さず、歩いた場所が今の登録先と同じで読めることだけを確かめる。"""
    if source is None:
        source = Source.of(source_scan.world_state(world, progress=prescan.counter("原本の一覧を確認しています")))
    root = worlds.world_dir(world)
    if source.sig is None or root is None:
        raise _Unknown("原本のフォルダを確認できません")
    if not _same_root(source.root, Path(root)):
        raise _Unknown("原本のフォルダが確認中に変わったか、読めなくなりました")
    if not source.complete or any(None in identity for identity in source.manifest.values()):
        raise _Unknown("読めない原本かフォルダがあり、必要な容量を確認できません")
    return Path(root).absolute(), source.manifest


def _same_root(walked: Path | None, root: Path) -> bool:
    """実際に歩いた場所 `walked` が、今の登録先と同じ実体で、今も一覧を読めるか。"""
    if walked is None:
        return False
    try:
        with os.scandir(root) as entries:
            next(entries, None)
        return not root.is_symlink() and root.resolve() == walked
    except OSError:
        return False


def _estimate(world, record, choices, current_dim, source=None) -> list[dict]:
    embedding = bool(record["settings"].get("provider")) and not os.environ.get("SHERPA_DISABLE_EMBED")
    usable = [choice for choice in choices if _usable(*choice, embedding)]
    results = {choice: _result(*choice, ["行数か次元が指定できる範囲にありません"]) for choice in choices}
    if not usable:
        return list(results.values())
    root, manifest = _scan(world, source)
    found = initial_space.take_inventory(world, manifest, root)
    rows = list(dict.fromkeys(n for n, _ in usable))
    dims = list(dict.fromkeys(d for _, d in usable)) if embedding else []
    with saved_work.opened(world, rows, dims, always=True) as work:
        pending = found.pending(work)
        work.measure(prescan.counted(initial_space.MEASURE_LABEL, found.sources), root)
        survey = _Survey(world, record, found.manifest, pending, found.measured, disk_estimate.initial_cache_linked(),
                         disk_estimate.place_filesystems(world), work, embedding, [], found.reused)
        survey.notes = _common_notes(survey)
        for choice in usable:
            results[choice] = _option(survey, *choice, current_dim)
    return list(results.values())


def _common_notes(survey) -> list[str]:
    notes = []
    source_ext, text_ext = disk_estimate._family_sets()
    media = getattr(survey.measured, "media", {})
    counts = disk_estimate._new_counts()
    uncounted = 0
    for name, identity in survey.manifest.items():
        if name in survey.reused:
            continue
        family = disk_estimate.family_of(name, source_ext, text_ext)
        disk_estimate._add(counts, family, identity[2], media=media.get(name))
        uncounted += family == "xlsx" and name in survey.pending and name not in survey.measured
    converted = sum(name.lower().endswith(tuple(survey.work._rag_exts)) for name in survey.pending)
    archives = counts["families"]["archive"][0]
    unknown_images = disk_estimate.ocr_unknown_files(counts)
    if converted:
        notes.append(f"{converted:,}件の資料は使い回せる変換結果を確認できないため、変換し直す量で見積もっています")
    if uncounted:
        notes.append(f"{uncounted:,}件の未変換のExcelは行数を確認できないため、ファイルの大きさから見積もっています。実際の必要量はこれより多いことがあります")
    if archives:
        notes.append(f"{archives:,}件の書庫は、展開済みの中身を使い回せると確認できないため、最初から展開する量で見積もっています")
    if unknown_images:
        notes.append(f"{unknown_images:,}件の資料は画像の数が分からず、文字読み取りで増える分を含んでいません")
    if not survey.embedding:
        notes.append("埋め込みを使わない設定のため、行数と次元は容量に影響しません")
    elif survey.record["settings"].get("provider") == "infinity" and survey.work.vectors is not None:
        notes.append("保存済みの埋め込みは、再開時に同じモデルと確認できた場合だけ使い回せます")
    return notes


def _option(survey, rows, dim, current_dim) -> dict:
    counts, warnings = _input_counts(survey, rows, dim)
    warnings = [*survey.notes, *warnings]
    if survey.embedding and dim != current_dim:
        warnings.append("今と違う次元で保存した埋め込みは使い回せず、消さずに残ります")
    needs = _needs(survey, rows, dim if survey.embedding else 0)
    space, notes = _space(needs, survey.fss, es_write=bool(survey.manifest))
    return _result(rows, dim, [*warnings, *notes], **counts, **space)


def _input_counts(survey, rows, dim) -> tuple[dict, list[str]]:
    """`(inputs・reused・recompute, 警告)`。数えられない資料が 1 件でもあれば、全体の件数は言い切らない。"""
    if not survey.embedding:
        return {"inputs": 0, "reused": 0, "recompute": 0}, []
    counter = survey.work.plans[rows].counter
    hits, inputs = counter.hits(dim), counter.inputs()
    warnings = []
    if hits is None:
        warnings.append("保存済みの埋め込みを照合できないため、全部を計算し直す量で見積もっています")
    if inputs is None:
        return {}, warnings
    if survey.work.unmeasured:
        saved = "" if hits is None else f"（うち保存済み{hits:,}件）"
        warnings.append(f"{survey.work.unmeasured:,}件の資料は埋め込む文の数を確認できません。"
                        f"確認できた資料の分は{inputs:,}件{saved}です")
        return {}, warnings
    if hits is None:
        return {"inputs": inputs}, warnings
    return {"inputs": inputs, "reused": hits, "recompute": inputs - hits}, warnings


def _needs(survey, rows, dim) -> dict:
    """実行時の `initial_space.check_registration` と同じ式で、この条件の必要量を出す。"""
    def needs_of(items):
        return disk_estimate.manifest_needs(items, dim, initial=True, measured=survey.measured,
                                            linked=survey.linked, max_rows=rows)

    work = survey.work
    needs = work.remaining(needs_of(survey.manifest), needs_of(survey.pending), dim, rows,
                           linked=survey.linked, measured=survey.measured)
    scaled = disk_estimate.registration_cache_needs(needs, survey.world, dim)
    if dim and work.plans[rows].counter.hits(dim) is None:
        # 中身を読めないキャッシュにも追記されうるので、残っている形式の 1 行の大きさで見る。
        appended = needs["embed"] * disk_estimate._append_row_bytes(survey.world, dim) / disk_estimate._cache_row_bytes(dim)
        scaled = {**scaled, "embed": max(scaled["embed"], math.ceil(appended))}
    return scaled


def _space(needs, fss, *, es_write) -> tuple[dict, list[str]]:
    """最も余裕の少ない保存先の `(peak・final・free・margin・allowed, 警告)`。空きが分からず判断できなければ数値を入れない。"""
    lines = disk_estimate.assess(needs, fss, es_write=es_write, registration=True)["lines"]
    known = [line for line in lines if line["free_bytes"] is not None]
    unknown = [line for line in lines if line["free_bytes"] is None]
    blocked = [line["label"] for line in unknown if _REQUIRED.intersection(line["places"])]
    if blocked or not known:
        return {}, [f"{'・'.join(blocked) or '保存先'}の空きを確認できません"]
    certain = [_place(needs, line["places"], line["need_bytes"], line["free_bytes"]) for line in known]
    tightest = min(certain, key=lambda place: place["margin_bytes"])
    notes = []
    if tightest["margin_bytes"] >= 0:
        assumed, notes = _worst_case(needs, fss, known, unknown)
        tightest = min([tightest, *assumed], key=lambda place: place["margin_bytes"])
        if tightest["margin_bytes"] < 0:
            short = disk_estimate.fmt_bytes(-tightest["margin_bytes"])
            return {}, [*notes, f"保存先が同じディスクの場合は空きが約{short}不足するため、再開できると判断できません"]
    if len(known) > 1:
        labels = "・".join(disk_estimate.PLACE_LABELS[place] for place in tightest["places"])
        notes.append(f"保存先が複数あるため、余裕が最も少ない「{labels}」の値を示しています")
    margin, free = tightest["margin_bytes"], tightest["free_bytes"]
    if margin < 0:
        notes.append(f"空きが約{disk_estimate.fmt_bytes(-margin)}不足する見込みです")
    elif disk_estimate.judge(free - margin, free) == "tight":
        notes.append("空きの余裕が少ない見込みです")
    del tightest["places"]
    return {**tightest, "allowed": margin >= 0}, notes


def _place(needs, places, need, free) -> dict:
    settled = sum(math.ceil(needs[p] / disk_estimate._ES_PEAK_FACTOR) if p == "es" else needs[p]
                  for p in places if p != "tmp")
    return {"places": places, "peak_bytes": sum(needs[p] for p in places), "final_bytes": settled,
            "free_bytes": free, "margin_bytes": free - need}


def _worst_case(needs, fss, known, unknown) -> tuple[list[dict], list[str]]:
    """同じディスクかを確かめられない保存先を、同じだった場合として合算する。"""
    notes = []
    merged = [(line["places"], line["need_bytes"], line["free_bytes"]) for line in known]
    es = next((line for line in known if "es" in line["places"]), None)
    others = [line for line in known if line is not es]
    if es is not None and fss["es"].key == ("es",) and others:
        # ES から聞いた空きだけでは、どのディスクかは分からない。
        places = [*es["places"], *(p for line in others for p in line["places"])]
        need = es["need_bytes"] + sum(needs[p] for line in others for p in line["places"])
        merged.append((places, need, min(line["free_bytes"] for line in known)))
        notes.append("全文検索の索引が、ほかの保存先と同じディスクか確認できないため、同じ場合も含めて判断しています")
    extra = [p for line in unknown for p in line["places"]]
    if extra:
        size = sum(needs[p] for p in extra)
        merged = [([*places, *extra], need + size, free) for places, need, free in merged]
        labels = "・".join(disk_estimate.PLACE_LABELS[p] for p in extra)
        notes.append(f"{labels}の空きは確認できません。ほかの保存先と同じディスクの場合の量で判断しています")
    return [_place(needs, *item) for item in merged], notes
