"""計測専用: 合成資料（xlsx/docx/txt/pdf）を通常登録し、公開後の件数・埋め込みの投入本文数・秒数・容量を出す。

SYNTH_DIR＝合成資料のディレクトリ、SYNTH_DIM＝256/512/1024。tests/integration の fixture と補助モジュールを使う。
SYNTH_FORMAT＝xlsx/docx/pdf/txt の 1 つ。指定するとその形式だけを投入する。未設定なら全形式を混ぜる。
SYNTH_ROWS＝表の行数の上限。20/50、未設定なら 20。
"""
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import stat
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, embed_config, llm, store, worlds
from sherpa.es import base, embed_keep, indices, missing_vectors
from sherpa.publication import runtime, state

EXTENSIONS = {".xlsx", ".docx", ".txt", ".pdf"}
DIMENSIONS = {"256", "512", "1024"}
TABLE_MAX_ROWS = {"20", "50"}
FILES_PER_FORMAT = 10
DOC_BUCKETS = 1000  # 想定の 40 文書より十分大きくし、余分な文書も数えられるようにする
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
OBSERVE_SECONDS = 5
STATS_SETTLE_SECONDS = 11  # store の統計は既定で最大 10 秒キャッシュされ、公開前の値が返り得る
URL = "https://gpu.internal:7997"
MODEL = "sample"


class MeasureError(Exception):
    """本文やパスを含まない、そのまま表示してよい失敗理由。"""


def _require(ok, reason):
    if not ok:
        raise MeasureError(reason)


def _describe(exc):
    # 例外の文言には本文やパスが入り得るので、型と発生した関数だけを出す
    if isinstance(exc, MeasureError):
        return str(exc)
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    return f"{type(exc).__name__} in {frame.name}:{frame.lineno}"


def _vector(text, dim):
    rng = random.Random(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest())
    values = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


class FakeInfinity:
    def __init__(self, dim):
        self.dim = dim
        self.probes = set(embed_keep.REF_TEXTS)
        self.lock = threading.Lock()
        self.requests = self.texts = self.probe_texts = self.unexpected = 0
        self.seconds = 0.0

    def __call__(self, request, timeout=None):
        started = time.perf_counter()
        body = json.loads(request.data) if request.full_url == URL + "/embeddings" else {}
        if body.get("dimensions") != self.dim:
            with self.lock:
                self.unexpected += 1
            raise MeasureError("想定外の外部リクエスト")
        texts = body["input"]
        rows = [{"index": i, "embedding": _vector(text, self.dim)} for i, text in enumerate(texts)]
        payload = json.dumps({"model": MODEL, "data": rows}).encode()
        probes = sum(text in self.probes for text in texts)
        with self.lock:
            self.requests += 1
            self.probe_texts += probes
            self.texts += len(texts) - probes
            self.seconds += time.perf_counter() - started
        return io.BytesIO(payload)


def _selected_extensions():
    value = os.environ.get("SYNTH_FORMAT")
    if value is None:
        return EXTENSIONS
    _require("." + value in EXTENSIONS, "SYNTH_FORMAT は xlsx/docx/pdf/txt のいずれか 1 つ")
    return {"." + value}


def _copy_sources(root, extensions):
    value = os.environ.get("SYNTH_DIR")
    _require(value, "SYNTH_DIR が未設定")
    source = Path(value)
    _require(source.is_dir(), "SYNTH_DIR がディレクトリではない")
    copied = Counter()
    names = []
    for path in sorted(source.rglob("*")):
        ext = path.suffix.lower()
        if ext not in extensions or path.name.startswith("~$") or path.is_symlink() or not path.is_file():
            continue
        target = root / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        copied[ext[1:]] += 1
        names.append(path.relative_to(source).as_posix())
    _require(copied, "SYNTH_DIR に対象の拡張子の資料が無い")
    return dict(sorted(copied.items())), names


def _indexed_files(world, names):
    """検索対象の正確な件数と、文書ごとの件数。

    1 回の検索で返せるのは既定で 10000 件までなので、本文は取得せず Elasticsearch 側で doc_id ごとに数える。
    """
    index = base._index(world)
    caps = base._req("GET", f"/{index}/_field_caps?fields=doc_id,doc_id.keyword")["fields"]
    field = next((name for name in ("doc_id", "doc_id.keyword")
                  if caps.get(name) and all(kind.get("aggregatable") for kind in caps[name].values())), None)
    _require(field, "doc_id が集計できない型")
    body = {"size": 0, "track_total_hits": True, "query": {"match_all": {}},
            "aggs": {"docs": {"terms": {"field": field, "size": DOC_BUCKETS}}}}
    data = base._req("POST", f"/{index}/_search", body)
    total = data["hits"]["total"]
    _require(total["relation"] == "eq" and not data["timed_out"] and data["_shards"]["failed"] == 0,
             "検索対象の正確な件数を取得できていない")
    docs = {str(bucket["key"]): bucket["doc_count"] for bucket in data["aggregations"]["docs"]["buckets"]}
    counts = Counter(Path(doc_id).suffix.lower() for doc_id in docs)
    formats = {ext[1:]: counts.pop(ext, 0) for ext in sorted(EXTENSIONS)}
    # doc_id の先頭に登録元などが付いていても対応づけられるよう、末尾で照合する
    hits = [sum(count for doc_id, count in docs.items() if doc_id.endswith(name)) for name in names]
    return {"total": total["value"], "uncounted": total["value"] - sum(docs.values()), "formats": formats,
            "unknown": sum(counts.values()), "files_found": sum(hit > 0 for hit in hits),
            "min_hits_per_file": min(hits)}


def _coverage_problems(files, indexed, extensions):
    problems = []
    for name, found in indexed["formats"].items():
        copied = files.get(name, 0)
        wanted = FILES_PER_FORMAT if "." + name in extensions else 0
        if copied == found == wanted:
            continue
        reason = f"{name} が {wanted} 件ではない（投入 {copied}・索引 {found}）"
        if indexed["uncounted"]:
            reason += f"。文書別に数えられない {indexed['uncounted']} 件がある"
        if indexed["unknown"]:
            reason += f"。形式を判別できない文書 {indexed['unknown']} 件"
        problems.append(reason)
    expected = sum(files.values())
    if indexed["files_found"] != expected:
        problems.append(f"検索対象に 1 件も無いファイルがある: {expected - indexed['files_found']}/{expected}")
    return problems


def _sum_known(values):
    values = list(values)
    return None if not values or None in values else sum(values)


def _used_bytes(stats):
    used = {}
    for section in ("store", "translog"):
        value = ((stats or {}).get(section) or {}).get("size_in_bytes")
        used[section] = value if type(value) is int and value >= 0 else None
    used["used"] = _sum_known(used.values())
    return used


def _storage(world):
    """試験 world の索引ごとの使用バイト数と合計、不足の理由。取得できない値は None のまま残す。"""
    token = world.rsplit("_", 1)[-1]
    # 待機側などの索引も拾うため、world 固有の乱数部でも探す
    path = f"/{base._index(world)},*{token}*/_stats/store,translog?expand_wildcards=open,hidden"
    data = base._req("GET", path)
    found = data.get("indices") or {}
    _require(found, "容量の統計に索引が無い")
    _require(all(token in name for name in found), "容量の統計に試験 world のものと確認できない索引がある")

    per_index = {name: {scope: _used_bytes(stats.get(scope)) for scope in ("primaries", "total")}
                 for name, stats in sorted(found.items())}
    problems = [f"容量の値が欠けている: {name} {scope}.{key}"
                for name, scopes in per_index.items() for scope, used in scopes.items()
                for key in ("store", "translog") if used[key] is None]
    shards = data.get("_shards") or {}
    complete = shards.get("failed") == 0
    if not complete:
        problems.append(f"容量の統計を全シャードから取得できていない: failed={shards.get('failed')}")
    # 一部のシャードが欠けた合計は過小になるので出さない
    sums = {scope: {key: _sum_known(scopes[scope][key] for scopes in per_index.values()) if complete else None
                    for key in ("store", "translog", "used")}
            for scope in ("primaries", "total")}
    return {"indices": per_index, "sum": sums,
            "shards": {key: shards.get(key) for key in ("total", "successful", "failed")}}, problems


def _file_kind(path):
    # 中身で判定すると、開閉で同一プロセスの SQLite のロックを外し得るため、名前だけで分ける
    suffix = re.sub(r"-(wal|shm|journal)$", "", path.suffix.lower())
    if suffix in SQLITE_SUFFIXES:
        return "sqlite"
    return "markdown" if suffix == ".md" else "other" + suffix


def _local_usage(root, sources):
    """root 配下の通常ファイルの使用量と、不足の理由。ハードリンクは実体ごとに 1 回だけ数える。

    bytes は論理サイズ、allocated は割り当て済みブロックの合計。kinds と areas は投入元の資料を除いた内訳。
    """
    def fail(error):
        raise error

    paths = [Path(folder) / name for folder, _, names in os.walk(root, onerror=fail) for name in names]
    # 投入元と実体を共有する派生物は追加の容量を使わないので、投入元を先に数える
    paths.sort(key=lambda path: (not path.is_relative_to(sources), path))
    usage = {"sources": Counter(), "generated": Counter(), "kinds": {}, "areas": {}}
    seen = Counter()
    link_counts = {}
    for path in paths:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            continue
        inode = (info.st_dev, info.st_ino)
        seen[inode] += 1
        link_counts[inode] = info.st_nlink
        if seen[inode] > 1:
            continue
        size = {"files": 1, "bytes": info.st_size, "allocated": info.st_blocks * 512}
        if path.is_relative_to(sources):
            usage["sources"].update(size)
            continue
        area = "/".join(path.relative_to(root).parent.parts[:2]) or "."
        usage["generated"].update(size)
        usage["kinds"].setdefault(_file_kind(path), Counter()).update(size)
        usage["areas"].setdefault(area, Counter()).update(size)
    usage["duplicate_links"] = sum(seen.values()) - len(seen)
    # 一時ディレクトリの外とも実体を共有しているファイルの数。外側は調べない
    usage["shared_outside"] = sum(link_counts[inode] > count for inode, count in seen.items())
    problems = [f"一時ディレクトリ配下に {kind} のファイルが無い"
                for kind in ("sqlite", "markdown") if kind not in usage["kinds"]]
    return usage, problems


def _measure(world, tmp_path, monkeypatch, capsys):
    value = os.environ.get("SYNTH_DIM")
    _require(value in DIMENSIONS, "SYNTH_DIM は 256/512/1024 のいずれか")
    dim = int(value)
    value = os.environ.get("SYNTH_ROWS", "20")
    _require(value in TABLE_MAX_ROWS, "SYNTH_ROWS は 20/50 のいずれか")
    rows = int(value)
    extensions = _selected_extensions()
    single = len(extensions) == 1
    root = tmp_path / "docs"
    root.mkdir()
    files, names = _copy_sources(root, extensions)
    if single:
        _require(len(names) == FILES_PER_FORMAT, f"対象の形式の資料が {FILES_PER_FORMAT} 件ではない: {len(names)}")

    system = {"ollama_allowlist": ["gpu.internal:7997"], "embed_provider": "ollama",
              "ai_registry": {URL: {"name": "検索用", "kind": "infinity",
                                     "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
              "ai_assignments": {"embed": {"connection": URL, "model": MODEL}},
              "infinity_embed_dim": dim, "embed_table_max_rows": rows}
    fake = FakeInfinity(dim)
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(llm, "urlopen_no_redirect", fake)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))

    client = TestClient(api.app)
    started = time.perf_counter()
    response = client.post("/worlds", json={"path": str(root), "world_id": world})
    _require(response.status_code in (200, 202), f"登録の受付に失敗: HTTP {response.status_code}")
    drained = drain_ingest_queue()
    seconds = time.perf_counter() - started
    _require(drained == 1, f"処理した取り込みが 1 件ではない: {drained}")

    run_id = response.json()["run_id"]
    status = next(r for r in store.list_ingest_runs(world) if r["id"] == run_id)["status"]
    _require(status.startswith("auto_published"), f"公開されていない: {status}")
    _require(fake.unexpected == 0, f"想定外の外部リクエスト: {fake.unexpected} 件")
    settings = state.read(world)["live"]["settings"]
    # 既定の 20 のときは公開設定にキーが無いので、製品と同じ関数で実効値にして比べる
    table_max_rows = embed_config.effective_embed_table_max_rows(settings)
    count = indices.count(world)
    missing = missing_vectors.count_missing_vectors(world)
    problems = [reason for ok, reason in (
        (settings.get("dimensions") == dim, "公開された次元が指定と違う"),
        (table_max_rows == rows, f"公開された表の行数の上限が {rows} ではない: {table_max_rows}"),
        (count, "索引の件数が 0 または取得できない"),
        (fake.texts > 0, "埋め込みへの本文の投入が無い"),
        (missing == 0, f"ベクトルの欠けがある: {missing}"),
    ) if not ok]
    indexed = None
    try:
        indexed = _indexed_files(world, names)
    except Exception as exc:
        problems.append("文書別の件数を取得できない: " + _describe(exc))
    else:
        problems += _coverage_problems(files, indexed, extensions)
    storage = None
    time.sleep(STATS_SETTLE_SECONDS)
    try:
        storage, storage_problems = _storage(world)
    except Exception as exc:
        problems.append("索引の使用バイト数を取得できない: " + _describe(exc))
    else:
        problems += storage_problems
    local = None
    notes = []
    try:
        local, local_problems = _local_usage(tmp_path, root)
    except Exception as exc:
        problems.append("一時ディレクトリの使用量を取得できない: " + _describe(exc))
    else:
        # 派生物の種類は形式によって変わり得るので、1 形式だけのときは失敗にせず記録に留める
        (notes if single else problems).extend(local_problems)

    result = {"world": world, "format": next(iter(files)) if single else "mixed",
              "dim": dim, "table_max_rows": table_max_rows, "files": files, "status": status,
              "index_count": count, "indexed": indexed,
              "sent_inputs": fake.texts + fake.probe_texts, "embed_texts": fake.texts, "probe_texts": fake.probe_texts,
              "embed_requests": fake.requests, "seconds": round(seconds, 3), "mock_seconds": round(fake.seconds, 3),
              "storage_bytes": storage, "local_usage": local, "notes": notes, "problems": problems}
    # 不足があっても計測値を残すため、出力してから失敗にする
    with capsys.disabled():
        print("\nMIXED_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    time.sleep(OBSERVE_SECONDS)
    _require(not problems, " / ".join(problems))


def _cleanup(world):
    data = state.read(world)
    if data:
        for slot in (data["live"], data["standby"]):
            if slot and slot["slot"] == "B":
                runtime.delete(world, slot)
    if store.get_world(world):
        worlds.delete(world)
    state.clear(world, unregistered=True)


@pytest.mark.slow
def test_mixed_registration(auth_disabled, monkeypatch, tmp_path, capsys):
    world = "test_mixed_" + uuid4().hex[:12]
    failures = []
    try:
        _measure(world, tmp_path, monkeypatch, capsys)
    except Exception as exc:
        failures.append("計測: " + _describe(exc))
    finally:
        try:
            _cleanup(world)
        except Exception as exc:
            failures.append(f"片づけ（{world}）: " + _describe(exc))
    # except の外で失敗にする。中で失敗にすると、pytest が元の例外の文言まで連鎖して表示する
    if failures:
        pytest.fail(" / ".join(failures), pytrace=False)
