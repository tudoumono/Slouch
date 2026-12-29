"""新規登録で、書庫展開前と展開後に保存先ごとのピークを照合する。"""
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from .. import disk_estimate, disk_sources, file_hash, json_io, scope_infer, table_rows, worlds
from ..safe_open import open_file_nofollow_walk
from . import archive_extract, background, prescan, saved_work

_log = logging.getLogger("sherpa.ingest.convert")
_MEDIA_BUDGET_SEC = 30
_FIND_LABEL = "前回の読み取り結果を確認しています"
MEASURE_LABEL = "前回の結果から使える分を数えています"


def check_capacity(needs, fss, *, dim_known=True, es_write=False):
    report = disk_estimate.assess(needs, fss, es_write=es_write, registration=True)
    shortages = []
    for line in report["lines"]:
        if line["status"] != "short":
            continue
        places = line["places"]
        _log.warning("初回取り込みの空き不足 places=%s need_bytes=%d free_bytes=%d",
                     places, line["need_bytes"], line["free_bytes"])
        unknown = not dim_known and bool(needs.get("embed")) and bool({"embed", "es"}.intersection(places))
        reason = f"initial_space:{line['need_bytes']}:{line['free_bytes']}:{int(unknown)}:{','.join(places)}"
        shortages.append((line["free_bytes"], reason))
    if any(line["status"] == "unknown" for line in report["lines"]):
        # 置き場の特定ができない場合は各工程の実測による停止判定も必要。
        _log.warning("初回取り込みの保存先の一部を確認できません")
    if shortages:
        free, reason = shortages[0]
        raise background.LowDiskStop(free, failure_reason=reason, other_reasons=[r for _, r in shortages[1:]])


def _registration_dim(world):
    dim, known = disk_estimate.disk_estimate_dim.registration_dim(world)
    if not known:
        _log.warning("埋め込みの次元が未確認のため上限で見積もります dim=%d", dim)
    return dim, known


def _check_needs(world, needs, dim, known, *, es_write):
    needs = disk_estimate.registration_cache_needs(needs, world, dim)
    check_capacity(needs, disk_estimate.place_filesystems(world), dim_known=known, es_write=es_write)


def _read_checked(source_root, name, identity, deadline, read):
    """明細と同じ実体だと確かめた資料だけを `read` に渡す。確かめられなければ None。"""
    parts = tuple(name.split("/"))
    if time.monotonic() >= deadline or any(p in ("", ".", "..") for p in parts):
        return None
    try:
        fd = open_file_nofollow_walk(Path(source_root), parts)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or list(identity) != [st.st_mtime_ns, st.st_ctime_ns, st.st_size]:
                return None
            with os.fdopen(fd, "rb", closefd=False) as stream:
                return read(stream)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return None


def _measure_one(source_root, name, identity, deadline, media=None):
    """Excel の見積もり。`media` を渡すと、同じ読み取りで数えられた画像の数を `media[name]` に入れる。"""
    result, images = _read_checked(
        source_root, name, identity, deadline,
        lambda stream: disk_estimate.inspect_ooxml(stream, "xlsx", deadline=deadline)) or (None, None)
    if media is not None and images is not None:
        media[name] = images
    if result is None:
        return None
    coef = disk_estimate.COEFS["xlsx"]
    size = identity[2]
    floor = coef.chunks_per_mb * size / disk_estimate.MB + coef.chunks_file
    # 変換後の見直しは係数の見積もりとの差だけを足すため、ベクトルも係数の見積もりより小さくしない。
    vectors = (max(v, floor * disk_sources.xlsx_vector_ratio(n))
               for n, v in enumerate(getattr(result, "vectors", ()), 1))
    return disk_sources.MeasuredTables((max(result[0], coef.derived_ratio * size), max(result[1], floor)), vectors)


def _measure_xlsx(manifest, source_root):
    """小さいファイルでも行が多くなる表を、確認済みの明細と同じ場合だけ計測する。"""
    valid_root = source_root and Path(source_root).is_absolute()
    measured = disk_estimate.MeasuredSources()
    deadline = time.monotonic() + disk_estimate._MEASURE_BUDGET_SEC
    books = [(name, identity) for name, identity in manifest.items() if os.path.splitext(name)[1].lower() == ".xlsx"]
    missed = len(books)
    for name, identity in prescan.counted("Excel の行数を確認しています", books) if valid_root else ():
        result = _measure_one(source_root, name, identity, deadline, measured.media)
        if result is not None:
            missed -= 1
            measured[name] = result
    if missed:
        _log.warning("Excelの容量を係数で見積もった資料=%d 行数を確認した資料=%d", missed, len(measured))
    return measured


def _log_ocr_unknown(files):
    if files:
        _log.warning("画像の数が分からず、文字読み取りで増える容量を見積もりに含められない資料=%d", files)


def _with_media(measured, manifest, source_root):
    """Office の埋め込み画像の数を添える。Excel の計測で数えた分は読み直さない。数えられない資料は 0 枚とせず、`media` に入れない。"""
    if not disk_estimate.ocr_routes.ocr_enabled():
        return measured
    valid_root = source_root and Path(source_root).is_absolute()
    source_ext, text_ext = disk_estimate._family_sets()
    deadline = time.monotonic() + _MEDIA_BUDGET_SEC
    known = getattr(measured, "media", {})
    media = {}
    unknown = 0
    for name, identity in prescan.counted("資料の中の画像の数を確認しています", manifest.items()):
        family = disk_estimate.family_of(name, source_ext, text_ext)
        if family in ("legacy", "archive"):
            unknown += 1
        elif family in disk_estimate._MEASURED_FAMILIES:
            found = known.get(name)
            if found is None and valid_root:
                found = _read_checked(source_root, name, identity, deadline, disk_estimate.count_ooxml_media)
            if found is None:
                unknown += 1
            else:
                media[name] = found
    _log_ocr_unknown(unknown)
    return disk_estimate.MeasuredSources(measured, media)


def _count_regular(root):
    """展開先に実在するファイルの数。除外の設定によらず数え、通常のファイル以外があれば ValueError。"""
    def fail(exc):
        raise exc

    count = 0
    for folder, dirs, names in os.walk(root, onerror=fail):
        for name in (*dirs, *names):
            mode = os.lstat(os.path.join(folder, name)).st_mode
            if stat.S_ISREG(mode):
                count += 1
            elif not stat.S_ISDIR(mode):
                raise ValueError("展開先に通常のファイル以外があります")
    return count


def _is_reused(root, name, record, source_root, identity):
    """前の回が最後まで展開し、原本が同じため、次の同期が展開し直さない書庫か。

    守ること: `archive_extract.sync_world_archives` が展開を省く条件より緩めない。
    """
    if not isinstance(record, dict) or record.get("status") != "ok" or not record.get("content_hash"):
        return False
    source = Path(source_root, name)
    try:
        dest = archive_extract._archive_dest(root, name)
        if not dest.is_dir() or _count_regular(dest) != record.get("extracted_count"):
            return False
        if file_hash.sha256_hex(source) != record["content_hash"]:
            return False
        st = os.lstat(source)   # ハッシュの後に見て、読んでいる間の変更も検出する
    except (OSError, ValueError):
        return False
    return stat.S_ISREG(st.st_mode) and list(identity) == [st.st_mtime_ns, st.st_ctime_ns, st.st_size]


def _reused_archives(world, manifest, source_root):
    """`(展開し直さない書庫の名前, その展開済みファイルの明細)`。確かめられない書庫は含めない。"""
    names = [name for name in manifest if disk_estimate.archive_kind(name)]
    record_path = worlds.archive_manifest_path(world) if names else None
    # 中断の記録があると、同期は控えた書庫を展開し直す。
    if not names or os.path.lexists(record_path.with_suffix(".pending")):
        return frozenset(), {}
    try:
        records = json_io.read_json(record_path, default={})
        if not isinstance(records, dict):
            return frozenset(), {}
        root = worlds.archives_dir(world)
        reused = frozenset(name for name in prescan.counted("展開済みの圧縮ファイルを確認しています", names)
                           if _is_reused(root, name, records.get(name), source_root, manifest[name]))
        members = {}
        for rel, st in _expanded_files(root) if reused else ():
            parts = rel.split("/")
            if any("/".join(parts[:i]) in reused for i in range(1, len(parts))):
                members[rel] = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
        return reused, members
    except (OSError, ValueError):
        _log.warning("展開済みの書庫を確認できないため、最初から展開する容量で確認します: world=%s", world, exc_info=True)
        return frozenset(), {}


@dataclass(frozen=True)
class Inventory:
    """展開前の見積もりの材料。`reused` の書庫は本体を 0 バイトとし、展開済みの中身を `manifest` に並べる。"""
    manifest: dict
    measured: dict
    sources: list       # 変換結果を照合する `(rel, 実体の Path, 明細の値)`。`reused` の書庫本体は含めない
    reused: frozenset

    def pending(self, work):
        """使い回せる変換結果の無い資料の明細。"""
        saved = {name for name, path, _ in prescan.counted(_FIND_LABEL, self.sources) if work.find(name, path)}
        return {name: identity for name, identity in self.manifest.items() if name not in saved}


def take_inventory(world, manifest, source_root):
    """原本と、展開し直さない書庫の中身を調べる。原本の場所が分からなければ、明細だけで見る。"""
    valid_root = bool(source_root) and Path(source_root).is_absolute()
    reused, members = _reused_archives(world, manifest, source_root) if valid_root else (frozenset(), {})
    own = {name: identity for name, identity in manifest.items() if name not in reused}
    measured = _with_media(_measure_xlsx(own, source_root), own, source_root)
    sources = [(name, Path(source_root, name), identity) for name, identity in own.items()] if valid_root else []
    if not reused:
        return Inventory(manifest, measured, sources, reused)
    root = worlds.archives_dir(world).absolute()
    inside = _with_media(_measure_xlsx(members, root), members, root)
    measured = disk_estimate.MeasuredSources(
        {**measured, **inside}, {**getattr(measured, "media", {}), **getattr(inside, "media", {})})
    sources += [(name, root / name, identity) for name, identity in members.items()]
    emptied = {name: [*manifest[name][:2], 0] for name in reused}
    return Inventory({**own, **emptied, **members}, measured, sources, reused)


@dataclass(frozen=True)
class _Checked:
    """展開前の判定の結果。資料ごとの値は持たない。`exts` は、変換結果の照合で原本の属性を見る拡張子。"""
    digest: str
    needs: dict
    exts: frozenset


def _conditions(rows, linked, source_root, extracted_root):
    """資料のほかに、必要量を左右する条件。"""
    return (rows, linked, disk_estimate.ocr_routes.ocr_enabled(), [sorted(exts) for exts in disk_estimate._family_sets()],
            os.fspath(source_root), os.fspath(Path(extracted_root).absolute()))


def _expanded_digest(world, manifest, found, dim, rows, linked, source_root):
    """展開後の再判定と比べる値。展開し直す書庫か、読み直せば見積もりが増えうる中身があれば None。"""
    if not found.reused:
        return None
    source_ext, text_ext = disk_estimate._family_sets()
    ocr, media = disk_estimate.ocr_routes.ocr_enabled(), getattr(found.measured, "media", {})
    for name in found.manifest:
        family = disk_estimate.family_of(name, source_ext, text_ext)
        if family == "archive" and name not in found.reused:
            return None
        if name not in manifest and (family == "xlsx" and name not in found.measured
                                     or ocr and family in disk_estimate._MEASURED_FAMILIES and name not in media):
            return None

    def listed():
        yield from manifest.items()
        yield from ((name, identity) for name, identity in found.manifest.items() if name not in manifest)

    return saved_work.state_digest(
        world, dim, _conditions(rows, linked, source_root, worlds.archives_dir(world)), listed())


def _unchanged(world, checked, manifest, extracted_root, dim, rows, linked, index_manifest):
    """原本・展開先・保存済みの結果が、展開前の判定のときと同じか。同じなら `index_manifest` を展開後の構成にし、違えば空に戻す。

    守ること: 原本は共有フォルダにあるため、数え直すときにも属性を見る資料だけを、手元の照合が一致した後に見る。
    """
    if checked is None:
        return False
    try:
        source_root = worlds.world_dir(world)
    except worlds.WorldRegistryError:
        return False
    if source_root is None:
        return False
    index = {} if index_manifest is None else index_manifest

    def current():
        for name, values in prescan.counted(_FIND_LABEL, manifest.items()):
            if not disk_estimate.archive_kind(name):
                index[name] = values
            yield name, values
        for rel, st in prescan.counted("展開した資料を確認しています", _expanded_files(extracted_root)):
            if not disk_estimate.archive_kind(rel):
                if rel in index:
                    raise FileExistsError("expanded path collision")   # 数え直しに任せ、そこで取り込みを止める
                index[rel] = (None, None, st.st_size)
            yield rel, (st.st_mtime_ns, st.st_ctime_ns, st.st_size)

    if (saved_work.state_digest(world, dim, _conditions(rows, linked, source_root, extracted_root), current())
            == checked.digest and _same_sources(manifest, source_root, checked.exts)):
        return True
    index.clear()
    return False


def _same_sources(manifest, source_root, exts):
    """数え直すときに属性を見る原本が、明細と同じか。違うものが見つかれば、残りは見ない。"""
    source_ext, text_ext = disk_estimate._family_sets()
    names = (name for name in manifest if Path(name).suffix.lower() in exts
             or disk_estimate.family_of(name, source_ext, text_ext) == "document")
    try:
        for name in prescan.counted(_FIND_LABEL, names):
            st = os.lstat(Path(source_root, name))
            if list(manifest[name]) != [st.st_mtime_ns, st.st_ctime_ns, st.st_size]:
                return False
    except OSError:
        return False
    return True


def check_registration(world, manifest, source_root=None):
    """書庫の展開前に、これから増える量を判定する。前の回が残した展開済みの書庫・変換結果・埋め込みは、空きに反映済みなので除く。

    すべての書庫が展開済みで、保存済みの結果と照合できたときだけ、展開後の再判定が照合を省けるよう、戻り値の `checked` に必要量を添える。
    """
    dim, known = _registration_dim(world)
    found = take_inventory(world, manifest, source_root)
    measured = found.measured
    rows, linked = table_rows.for_world(world), disk_estimate.initial_cache_linked()
    # 守ること: 照合の前に取る（照合の途中で変わったものを、同じと見なさない）。
    digest = _expanded_digest(world, manifest, found, dim, rows, linked, source_root)

    def needs_of(items):
        return disk_estimate.manifest_needs(items, dim, initial=True, measured=measured, linked=linked, max_rows=rows)

    needs = needs_of(found.manifest)
    if found.sources:
        with saved_work.opened(world, [rows], [dim]) as work:
            if work is not None:
                needs = work.reduced(needs, needs_of(found.pending(work)), prescan.counted(MEASURE_LABEL, found.sources),
                                     source_root, dim, rows, linked=linked, measured=measured)
                if digest is not None and not work.read_failed:
                    measured.checked = _Checked(digest, needs, work.source_exts())
    _check_needs(world, needs, dim, known, es_write=bool(manifest))
    return measured


class _Pending:
    """展開後の集計と同時に、変換結果の残っていない資料だけの集計と、文を数える資料の一覧を作る。"""

    def __init__(self, work, source_root):
        self.source_root = source_root
        self.counts = disk_estimate._new_counts()
        self.measured = disk_estimate.MeasuredSources()
        self.sources = []
        self._work = work

    def add(self, root, name, identity, family, estimate, media):
        path = Path(root, name)
        self.sources.append((name, path, identity))
        if estimate is not None:
            self.measured[name] = estimate
        if media is not None:
            self.measured.media[name] = media
        if not self._work.find(name, path):
            disk_estimate._add(self.counts, family, identity[2], measured=estimate, registration_rel=name, media=media)


def _pending_for(world, work):
    if work is None:
        return None
    try:
        root = worlds.world_dir(world)
    except worlds.WorldRegistryError:
        root = None
    if root is None:
        _log.warning("原本の場所を確認できないため、全件分の容量で確認します: world=%s", world)
        return None
    return _Pending(work, root)


def _expanded_files(root):
    """展開先だけを列挙し、`(rel, stat)` を返す。symlink は辿らない。

    読めない箇所を 0 バイト扱いにすると過小見積もりになるため、OSError は呼び出し元へ送出する。
    """
    try:
        mode = os.lstat(root).st_mode
    except FileNotFoundError:
        return  # 展開できた書庫が 1 つも無い場合
    if not stat.S_ISDIR(mode):
        raise NotADirectoryError(os.fspath(root))
    for path, rel in scope_infer.safe_files(root, strict=True):
        yield rel, path.stat(follow_symlinks=False)


def _expanded_counts(manifest, extracted_root, measured=None, *, index_manifest=None, pending=None):
    """確認済み明細と展開先の実測を合算する。明細に書庫が無ければ None を返す。`pending` があれば、同じ実測をそこにも足す。"""
    counts = disk_estimate._new_counts()
    source_ext, text_ext = disk_estimate._family_sets()
    archives = []
    known_media = getattr(measured, "media", {})

    def add(root, name, identity, family, estimate, media):
        disk_estimate._add(counts, family, identity[2], measured=estimate, registration_rel=name, media=media)
        if pending is not None:
            pending.add(root, name, identity, family, estimate, media)

    for name, values in prescan.counted(_FIND_LABEL, manifest.items()):
        family = disk_estimate.family_of(name, source_ext, text_ext)
        if family == "archive":
            archives.append(name)
            # 中身は展開先の実測で数えるため、書庫本体は件数だけを残す。
            disk_estimate._add(counts, "other", 0)
            if pending is not None:
                disk_estimate._add(pending.counts, "other", 0)
        else:
            add(pending and pending.source_root, name, values, family,
                measured.get(name) if measured else None, known_media.get(name))
    if not archives:
        return None

    if index_manifest is not None:
        # ES で再判定する明細だけを展開後の構成にする。原本の変更検出用の明細は変えない。
        index_manifest.update(manifest)
        for name in archives:
            del index_manifest[name]
    files = size_total = nested = 0
    deadline = time.monotonic() + disk_estimate._MEASURE_BUDGET_SEC
    missed = 0
    ocr = disk_estimate.ocr_routes.ocr_enabled()
    for rel, st in prescan.counted("展開した資料を確認しています", _expanded_files(extracted_root)):
        size = st.st_size
        family = disk_estimate.family_of(rel, source_ext, text_ext)
        if family == "archive":
            # 残った入れ子書庫は再展開しないため、展開係数の掛からない族に入れる。
            family = "other"
            nested += 1
        elif index_manifest is not None:
            if rel in index_manifest:
                raise FileExistsError("expanded path collision")
            index_manifest[rel] = (None, None, size)
        estimate, images = None, {}
        identity = (st.st_mtime_ns, st.st_ctime_ns, size)
        if family == "xlsx":
            estimate = _measure_one(extracted_root, rel, identity, deadline, images if ocr else None)
            missed += estimate is None
        media = images.get(rel)
        if ocr and media is None and family in disk_estimate._MEASURED_FAMILIES:
            media = _read_checked(extracted_root, rel, identity, deadline, disk_estimate.count_ooxml_media)
        add(extracted_root, rel, identity, family, estimate, media)
        files += 1
        size_total += size
    if missed:
        _log.warning("書庫内のExcelの容量を係数で見積もった資料=%d", missed)
    _log_ocr_unknown(disk_estimate.ocr_unknown_files(counts))
    _log.info("書庫展開後の再集計 archives=%d files=%d bytes=%d nested=%d",
              len(archives), files, size_total, nested)
    return counts


def check_expanded_registration(world, manifest, extracted_root, measured=None, *, index_manifest=None):
    """書庫の展開後・変換前に、残りの工程の必要量を再判定する。

    原本は再走査せず、`manifest` の明細と `extracted_root` の実測だけを使う。
    展開済みファイルと、前の回が残した変換結果・埋め込みの容量は現在の空きから既に引かれているため、必要量には足さない。
    展開前の判定から何も変わっていなければ、変換結果を照合し直さず、同じ必要量を今の空きと比べる。
    `index_manifest` は空の辞書を渡す。
    再判定したら True、書庫が無く不要なら False を返す。不足時は LowDiskStop を送出する。
    """
    if not any(disk_estimate.archive_kind(name) for name in manifest):
        return False
    dim, known = _registration_dim(world)
    rows, linked = table_rows.for_world(world), disk_estimate.initial_cache_linked()
    checked = getattr(measured, "checked", None)
    if _unchanged(world, checked, manifest, extracted_root, dim, rows, linked, index_manifest):
        _log.info("展開前の確認から変わっていないため、同じ必要量で空きを確認します: world=%s", world)
        _check_needs(world, checked.needs, dim, known, es_write=True)
        return True

    def needs_of(counts):
        return disk_estimate.compute_needs(counts, None, mode="register", dim=dim, linked=linked, max_rows=rows)

    with saved_work.opened(world, [rows], [dim]) as work:
        pending = _pending_for(world, work)
        counts = _expanded_counts(manifest, extracted_root, measured, index_manifest=index_manifest, pending=pending)
        needs = needs_of(counts)
        if pending is not None:
            needs = work.reduced(needs, needs_of(pending.counts), prescan.counted(MEASURE_LABEL, pending.sources),
                                 pending.source_root, dim, rows, linked=linked, measured=pending.measured)
    _check_needs(world, needs, dim, known, es_write=True)
    return True
