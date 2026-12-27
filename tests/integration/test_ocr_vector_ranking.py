"""OCR の短い断片が増えた後に意味検索の先頭が入れ替わる原因を、実物の Infinity のベクトルで切り分ける。

資料は `test_unattended_combined` と同じ 4 冊とスキャン PDF。Infinity は止めず、OCR の後の反映も同じプロセスで行う。
合格の基準は `test_infinity_real_outage.check_search` のまま（どの質問も k=1 で正しい表）。順位が入れ替わればこの試験は失敗する。
失敗しても、切り分けの結果は SYNTH_CONTROL の `ranking.json` に残る。段階ごとに書き足し、`steps` に各段階の成否と時間を残す。

単独での送り直しは、文・接続先・モデル・次元の設定が同じなら OCR の前後で 1 回だけ送り、結果を使い回す（`single_sends`）。
このため、同じ文の再計算の値が OCR の前後で変わるかは分からない。索引の値・製品の検索・登録時のベクトルは使い回さず、段階ごとに調べる。

環境変数は `test_unattended_combined` と同じ 3 つ。SYNTH_CONTROL には空のディレクトリを指定する（合図のやり取りは無い）。

`cause` の読み方（上から順に当てはまったもの）:
- registered_vector: 登録されたベクトルが、送信の結果か、同じ文の再計算と合わない
- search_path: 製品の検索の先頭が、同じ質問ベクトルでの総当たりの先頭と違う
- query_batch: 質問だけを単独で送り直すと、総当たりの先頭が変わる
- quantization: 縮める前のベクトルどうしで比べると、先頭が変わる
- correct: どの経路でも正しい表が先頭
- model: どの経路でも同じ誤った資料が先頭。`settings` の次元・質問の書式ごとの差で、設定で変わるかを見る
"""
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import test_infinity_real_outage as outage
import test_unattended_combined as combined
import test_unattended_ocr as ocr_case
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient
from test_infinity_real_outage import server, world  # 既存の fixture をこのファイルでも使う
from test_unattended_combined import ocr_on, paddle

from sherpa import api, embeddings, infinity, scope_sel
from sherpa.es import base, search
from sherpa.ingest import ocr_followup
from sherpa.publication import binding, state

TOP = 10
STORED_MIN = 0.9999       # 送信の結果と索引の値。同じ縮め方なので一致するはず
RECOMPUTED_MIN = 0.99     # まとめて送った登録時と単独の再計算。縮める誤差と、同時に送る文の違いによる誤差を許す
PATH_CAUSES = {"registered_vector", "search_path", "query_batch", "quantization"}
# Qwen3-Embedding のモデルカードにある質問側の書式。製品は使っていないので、比較にだけ使う
INSTRUCTED = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{}"
# 短さと意味の無さを分けて見るための合成文
PROBES = {
    "short_word": "ZEBRASCAN",
    "short_other_word": "QWJKVXPL",
    "short_digit": "0",
    "word_in_sentence": "この画像には ZEBRASCAN と書かれています。",
    "word_repeated": " ".join(["ZEBRASCAN"] * 60),
}

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(bool(combined.MISSING), reason=f"未実施です（未指定: {', '.join(combined.MISSING)}）"),
]


def error_name(exc):
    return exc.kind if isinstance(exc, infinity.InfinityError) else type(exc).__name__


class Trace:
    """製品の送信を素通しして文とベクトルを控える。`alone` は `calls` に控えずに 1 件ずつ送り直し、同じ文・同じ設定なら前の結果を返す。"""

    def __init__(self, send):
        self._send = send
        self._last = None
        self._alone = {}
        self.calls = []
        self.singles = []   # 単独の送信ごとの記録。文そのものは残さない

    def embed(self, endpoint, model, texts, **options):
        vectors = self._send(endpoint, model, texts, **options)
        self._last = (endpoint, model, options)
        self.calls.append((list(texts), list(vectors)))
        return vectors

    def alone(self, text, **changes):
        endpoint, model, options = self._last
        settings = {"dimension": None, "requested_dim": None, **options, "timeout": 120, **changes}
        # 待つ時間は結果に影響しないので、同じ設定かどうかの判定から外す
        key = (endpoint, model, text, tuple(sorted(
            (name, repr(sorted(value) if name == "allowed_urls" else value))
            for name, value in settings.items() if name != "timeout")))
        if key in self._alone:
            vector, entry = self._alone[key]
            entry["reused"] += 1
            return vector
        entry = {"chars": len(text), "requested_dim": settings["requested_dim"], "reused": 0, "error": None}
        self.singles.append(entry)
        started = time.monotonic()
        try:
            vector, = self._send(endpoint, model, [text], **settings)
        except BaseException as exc:
            entry["error"] = error_name(exc)
            raise
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
        self._alone[key] = (vector, entry)
        return vector

    def find(self, body, start=0):
        """`body` を送ったときの (文, ベクトル, 同時に送った文の数)。前後に何か足して送る場合も拾う。"""
        sent = [(text, vector, len(texts)) for texts, vectors in self.calls[start:]
                for text, vector in zip(texts, vectors, strict=True)]
        marks = set(outage.MARKER.findall(body))
        found = ([s for s in sent if s[0] == body] or [s for s in sent if body in s[0]]
                 or [s for s in sent if marks and set(outage.MARKER.findall(s[0])) == marks])
        assert found, f"送った文が見つかりません: {body[:60]!r}"
        return found[-1]


@dataclass
class Row:
    """ベクトルを持つ断片。`registered` は登録時に返ったベクトル、`alone` は同じ文を単独で送り直したもの（送り直すまでは None）。"""
    id: str
    key: tuple
    ocr: bool
    sent: str
    sent_as_is: bool
    batch: int
    registered: list
    alone: list | None = None


@dataclass
class Searched:
    """製品の検索 1 回分。`used` は製品が使った質問ベクトル、`exact` はそれでの総当たりの順位。"""
    sent: str
    used: list
    product: tuple
    exact: list


class Report(dict):
    """`ranking.json` の中身。強制終了でも直前の段階までが読めるよう、都度書き出す。"""

    def __init__(self, path, **data):
        super().__init__(steps=[], **data)
        self._path = path

    def save(self):
        part = self._path.with_suffix(".part")
        part.write_text(json.dumps(self, ensure_ascii=False, indent=2), encoding="utf-8")
        part.replace(self._path)   # 書きかけで止まっても、前の記録を壊さない

    @contextmanager
    def step(self, name):
        """段階の成否と時間を残す。失敗は記録してそのまま上げる。"""
        entry = {"step": name, "state": "running"}
        self["steps"].append(entry)
        self.save()
        started = time.monotonic()
        try:
            yield
            entry["state"] = "done"
        except BaseException as exc:
            entry.update(state="failed", error=error_name(exc))
            raise
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
            self.save()


@pytest.fixture
def trace(server, monkeypatch):
    server.gated = True   # 停止の合図を待たせない
    traced = Trace(server._send)
    monkeypatch.setattr(server, "_send", traced.embed)
    return traced


@pytest.fixture
def report(server, trace):
    """途中で失敗しても、そこまでの記録を残す。"""
    path = server.control / "ranking.json"
    assert not path.exists(), "前回の記録 ranking.json が残っています"
    data = Report(path, single_sends=trace.singles)
    try:
        yield data
    finally:
        data.save()


def cosine(left, right):
    left, right = [float(x) for x in left], [float(x) for x in right]
    return sum(a * b for a, b in zip(left, right, strict=True)) / (math.hypot(*left) * math.hypot(*right))


def label(key):
    return "#".join(map(str, key))


def full_vector(trace, text):
    """次元を指定しないときの、モデル本来の次元のベクトル。"""
    return trace.alone(text, dimension=None, requested_dim=None)


# ---- 索引 ----

def embedding_mapping(world):
    mapping, = base._req("GET", f"/{base._index(world)}/_mapping").values()
    return mapping["mappings"]["properties"]["embedding"]


def read_rows(world, trace):
    index = base._index(world)
    base._req("POST", f"/{index}/_refresh")
    hits = base._req("POST", f"/{index}/_search", {
        "size": 1000, "track_total_hits": True, "query": {"exists": {"field": "embedding"}},
        "_source": ["doc_id", "chunk_id", "text", "vector_text", "extraction_method"]})["hits"]
    assert hits["total"]["value"] == len(hits["hits"])
    rows = []
    for hit in hits["hits"]:
        source = hit["_source"]
        body = source.get("vector_text") or source["text"]
        sent, registered, batch = trace.find(body)
        rows.append(Row(id=hit["_id"], key=(source["doc_id"], source.get("chunk_id")),
                        ocr=source.get("extraction_method") == "ocr_text", sent=sent, sent_as_is=sent == body, batch=batch,
                        registered=registered))
    return rows


def index_cosines(world, vector, count):
    """製品と同じ形に縮めた `vector` と、索引の全ベクトルの類似度。対象が k 件以下の絞り込みを付け、近似でなく総当たりにする。"""
    query_vector = embeddings.vector_to_es_bytes(vector)
    assert query_vector is not None
    hits = base._req("POST", f"/{base._index(world)}/_search", {
        "size": count, "_source": False,
        "knn": {"field": "embedding", "query_vector": query_vector, "k": count, "num_candidates": max(50, count),
                "filter": {"exists": {"field": "embedding"}}}})["hits"]["hits"]
    assert len(hits) == count
    return {hit["_id"]: 2 * hit["_score"] - 1 for hit in hits}   # ES の cosine の点数は (1 + cos) / 2


def compare_stored(world, row, count):
    """登録時に返ったベクトルと索引の値。推論は要らない。"""
    stored = index_cosines(world, row.registered, count)[row.id]
    return {"ocr": row.ocr, "chars": len(row.sent), "sent_as_is": row.sent_as_is, "sent_together": row.batch,
            "stored": round(stored, 5), "stored_ok": stored >= STORED_MIN}


def compare_recomputed(world, row, count, stored_ok):
    recomputed = index_cosines(world, row.alone, count)[row.id]
    return {"recomputed": round(recomputed, 5),
            "recomputed_unquantized": round(cosine(row.registered, row.alone), 5),
            "ok": stored_ok and recomputed >= RECOMPUTED_MIN}


# ---- 質問ごとの順位 ----

def ranked(scores, rows):
    keys = {row.id: row.key for row in rows}
    return [(keys[i], score) for i, score in sorted(scores.items(), key=lambda item: -item[1])]


def summarize(ranking, expected):
    """資料ごとの最良の類似度と、正しい表が残りの最良をどれだけ上回るか（負なら負けている）。"""
    best = {}
    for (doc_id, _chunk), score in ranking:
        best.setdefault(doc_id, score)
    margin = best[expected] - max(score for doc_id, score in best.items() if doc_id != expected)
    return {"margin": round(margin, 4), "best_by_source": {doc_id: round(score, 4) for doc_id, score in best.items()}}


def cause_of(expected, registered_ok, product, exact, resent, unquantized):
    if not registered_ok:
        return "registered_vector"
    if product != exact:
        return "search_path"
    if resent != exact:
        return "query_batch"
    if unquantized != resent:
        return "quantization"
    return "correct" if product[0] == expected else "model"


def search_question(world, rows, trace, question, expected):
    """製品の検索と、同じ質問ベクトルでの総当たり。単独での送り直しは要らない。"""
    start = len(trace.calls)
    first, reason = search.search_knn_only(world, question, scope_paths=scope_sel.ALL, k=1)
    assert reason is None and len(first) == 1, question
    sent, used, together = trace.find(question, start)
    top, reason = search.search_knn_only(world, question, scope_paths=scope_sel.ALL, k=TOP)
    assert reason is None and top, question

    exact = ranked(index_cosines(world, used, len(rows)), rows)
    product = (first[0]["doc_id"], first[0].get("chunk_id"))
    entry = {
        "expected": expected,
        "cause": None,   # 送り直しとの比較が済むまで決まらない
        "query": {"sent_as_is": sent == question, "sent_together": together},
        "product_k1": label(product),
        "product_top": [[label((hit["doc_id"], hit.get("chunk_id"))), round(2 * hit["score"] - 1, 4)] for hit in top],
        "exact_top": [[label(key), round(score, 4)] for key, score in exact[:TOP]],
        "exact": summarize(exact, expected),
    }
    return entry, Searched(sent=sent, used=used, product=product, exact=exact)


def compare_resent(world, rows, trace, entry, searched, registered_ok):
    """`entry` に、質問を単独で送り直したときの順位と原因を足す。"""
    expected = entry["expected"]
    alone = trace.alone(searched.sent)
    resent = ranked(index_cosines(world, alone, len(rows)), rows)
    unquantized = ranked({row.id: cosine(alone, row.alone) for row in rows}, rows)
    entry["query"]["used_vs_alone"] = round(cosine(searched.used, alone), 5)
    entry["resent"] = summarize(resent, expected)
    entry["unquantized"] = summarize(unquantized, expected)
    entry["cause"] = cause_of(expected, registered_ok, searched.product, searched.exact[0][0], resent[0][0],
                              unquantized[0][0])


# ---- 短文・次元・質問の書式の効果 ----

def compare_settings(rows, trace, report):
    """質問の書式と次元の組ごとに、資料の順位と合成文の類似度を並べる。どれも 1 件ずつ送り、同時に送る文の影響を除く。"""
    probes = dict(PROBES)
    for name, items, _question in outage.BOOKS:
        group = next(row for row in rows if row.key[0] == f"{name}.xlsx" and outage.MARKER.search(row.sent))
        probes[f"{name}_names_only"] = "、".join(items)
        probes[f"{name}_one_row"] = f"{outage.MARKER.search(group.sent).group()} {items[0]}0 東"
        probes[f"{name}_group"] = group.sent
        probes[f"{name}_group_without_ids"] = outage.MARKER.sub("", group.sent)
    result = report["settings"] = {}
    for size, embed in (("configured", trace.alone), ("native", lambda text: full_vector(trace, text))):
        with report.step(f"settings.{size}"):
            stored = {row.id: embed(row.sent) for row in rows}
            vectors = {name: embed(text) for name, text in probes.items()}
            for style, template in (("plain", "{}"), ("instructed", INSTRUCTED)):
                table = result[f"{size}_{style}"] = {"dimensions": len(vectors["short_word"])}
                for name, _items, question in outage.BOOKS:
                    query = embed(template.format(question))
                    ranking = ranked({row_id: cosine(query, vector) for row_id, vector in stored.items()}, rows)
                    table[name] = {"top": label(ranking[0][0]), **summarize(ranking, f"{name}.xlsx"),
                                   "probes": {probe: round(cosine(query, vector), 4) for probe, vector in vectors.items()}}
                    report.save()


def compare(world, trace, report, stage):
    """送り直しが時間切れになっても登録と順位の記録が残るよう、送り直しの要らない比較を先に済ませる。"""
    with report.step(stage), binding.bind(world, state.read(world)["live"]):
        mapping = report["mapping"] = embedding_mapping(world)
        assert mapping.get("similarity", "cosine") == "cosine", mapping   # 違えば、点数を類似度へ戻す式が合わない

        with report.step(f"{stage}.stored"):
            rows = read_rows(world, trace)
            registered, questions = {}, {}
            report[stage] = {"vectors": len(rows), "registered": registered, "questions": questions}
            for row in rows:
                registered[label(row.key)] = compare_stored(world, row, len(rows))

        searched = {}
        with report.step(f"{stage}.search"):
            for name, _items, question in outage.BOOKS:
                questions[name], searched[name] = search_question(world, rows, trace, question, f"{name}.xlsx")
                report.save()

        with report.step(f"{stage}.recomputed"):
            for row in rows:
                entry = registered[label(row.key)]
                row.alone = trace.alone(row.sent)
                entry.update(compare_recomputed(world, row, len(rows), entry["stored_ok"]))
                report.save()

        with report.step(f"{stage}.resent"):
            registered_ok = all(entry["ok"] for entry in registered.values())
            for name, entry in questions.items():
                compare_resent(world, rows, trace, entry, searched[name], registered_ok)
                report.save()
    return rows, {name: entry["cause"] for name, entry in questions.items()}


def test_ocr_chunks_do_not_displace_the_right_table(paddle, server, world, ocr_on, trace, report, tmp_path):
    with report.step("registration"):
        root = tmp_path / "docs"
        combined.write_sources(root)
        response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
        assert response.status_code in (200, 202), response.text
        run_id = response.json()["run_id"]
        assert drain_ingest_queue() == 1
        combined.check_books(world, run_id)
    compare(world, trace, report, "before_ocr")

    with report.step("ocr"):
        assert ocr_case.run_ocr(paddle) >= len(combined.PLACES)
        wait, _started = ocr_case.follow_up(world)
        progress = ocr_followup.summary(world)
        assert wait == ocr_followup.IDLE_SEC, progress
        assert progress["done"] >= len(combined.SCANNED) and (progress["pending"], progress["failed"]) == (0, 0), progress

    rows, causes = compare(world, trace, report, "after_ocr")
    with report.step("settings"):
        assert sum(row.ocr for row in rows) >= len(combined.PLACES)
        compare_settings(rows, trace, report)

    with report.step("verdict"):
        assert not PATH_CAUSES & set(causes.values()), f"経路による差があります（ranking.json を参照）: {causes}"
        assert set(causes.values()) == {"correct"}, f"経路の差は無く、モデルの類似度の順位が誤っています: {causes}"
        combined.check_ocr_found(world)
        combined.check_books(world, run_id)
