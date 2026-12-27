"""埋め込みと再利用の試験用に、ES の登録と検索を模擬する。"""
import io
import json
import math
import urllib.error
from array import array

from sherpa import es_publish
from sherpa.es import embed_fill, indices
from sherpa.es.ocr_index_chunks import METHOD


def _cos(a, b) -> float:
    return math.fsum(x * y for x, y in zip(a, b)) / math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))


def fresh_failures(monkeypatch) -> None:
    """プロセスの間残る失敗と隔離の記録を、この試験だけの空のものに替える（資料フォルダ ID が同じ別の試験と混ざらない）。"""
    for name in ("_embed_failed_at", "_destination_failed_at", "_isolated_at"):
        monkeypatch.setattr(embed_fill, name, {})


class OcrScan:
    """OCR の断片だけを読む scroll（`ocr_carry` の走査）への応答。ほかの要求には None を返し、元の偽の ES に任せる。"""

    _MARKED = {"term": {"extraction_method": METHOD}}

    def __init__(self):
        self._open: dict = {}   # scroll の ID → (残りの断片, 1 ページの件数, 返す欄)
        self._opened = 0

    def answer(self, method, path, body, rows_of) -> dict | None:
        """`rows_of(索引名か別名)` は `[(_id, 断片)]`。知らない索引なら None。"""
        if not isinstance(body, dict):
            return None
        if path == "/_search/scroll":
            ids = body.get("scroll_id") or []
            ids = [i for i in ([ids] if isinstance(ids, str) else ids) if i in self._open]
            if not ids:
                return None
            if method == "DELETE":
                for i in ids:
                    del self._open[i]
                return {"succeeded": True, "num_freed": len(ids)}
            return self._page(ids[0])
        filters = self._filters(body) if "/_search?scroll=" in path else None
        rows = rows_of(path.strip("/").split("/")[0]) if filters else None
        if rows is None:
            return None
        self._opened += 1
        scroll_id = f"ocr-scan-{self._opened}"
        found = [(i, doc) for i, doc in rows if all(self._matches(doc, clause) for clause in filters)]
        self._open[scroll_id] = (found, body.get("size", 10), body.get("_source"))
        return self._page(scroll_id)

    def _filters(self, body: dict) -> list | None:
        query = body.get("query") or {}
        filters = (query.get("bool") or {}).get("filter")
        if query != {"bool": {"filter": filters}} or not isinstance(filters, list) or self._MARKED not in filters:
            return None
        return filters if all(set(clause) <= {"term", "terms"} for clause in filters) else None

    @staticmethod
    def _matches(doc: dict, clause: dict) -> bool:
        (kind, condition), = clause.items()
        (field, want), = condition.items()
        return doc.get(field) in (want if kind == "terms" else [want])

    def _page(self, scroll_id: str) -> dict:
        rows, size, fields = self._open[scroll_id]
        self._open[scroll_id] = (rows[size:], size, fields)
        hits = [{"_id": i, "_source": {k: v for k, v in doc.items() if not isinstance(fields, list) or k in fields}}
                for i, doc in rows[:size]]
        return {"_scroll_id": scroll_id, "timed_out": False, "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {"hits": hits}}


class _ES:
    """ES の偽物。公開中の索引（別名の指す先）の `_meta`・作った物理索引・bulk の中身を持つ。"""

    def __init__(self):
        self.published: dict | None = None
        self.pub_name: str | None = None
        self.created: list = []
        self.metas: dict = {}
        self.bodies: dict = {}
        self.ids: dict = {}
        self.knn_calls = 0
        self.mapping_down = False
        self.bare_404 = False                                      # 本文の無い 404（索引が無いと確かめられない）
        self._ocr_scan = OcrScan()

    def _rows_of(self, name: str) -> list | None:
        idx = name if name in self.metas else self.pub_name
        return None if idx is None else list(zip(self.ids.get(idx, []), self.bodies.get(idx, [])))

    def req(self, method, path, body=None, **kw):
        scanned = self._ocr_scan.answer(method, path, body, self._rows_of)
        if scanned is not None:
            return scanned
        if path.endswith("/_mapping") and method == "GET":
            if self.mapping_down:
                raise urllib.error.URLError(OSError("down"))
            if self.bare_404:
                raise urllib.error.HTTPError(path, 404, "missing", {}, io.BytesIO(b""))
            if self.published is None:
                raise urllib.error.HTTPError(path, 404, "missing", {}, io.BytesIO(
                    json.dumps({"error": {"type": "index_not_found_exception"}, "status": 404}).encode()))
            return {self.pub_name: {"mappings": {"_meta": dict(self.published)}}}
        if "_bulk" in path:
            idx = path.strip("/").split("/")[0]
            lines = [json.loads(ln) for ln in body.strip().split("\n")]
            for doc in lines[1::2]:
                if "embedding" in doc:
                    doc["embedding"] = array("b", bytes.fromhex(doc["embedding"])).tolist()
            self.bodies.setdefault(idx, []).extend(lines[1::2])
            self.ids.setdefault(idx, []).extend(next(iter(a.values()))["_id"] for a in lines[0::2])
            return {"errors": False, "items": []}
        if path.endswith("/_search") and self.pub_name:
            return self._search(body)
        return {}

    def _search(self, body: dict) -> dict:
        rows = [(i, b) for i, b in zip(self.ids.get(self.pub_name, []), self.published_bodies()) if "embedding" in b]
        if "knn" in body:
            self.knn_calls += 1
            q = body["knn"]["query_vector"]
            want = set(body["knn"]["filter"]["ids"]["values"])
            return {"hits": {"hits": [{"_id": i, "_score": (1 + _cos(q, b["embedding"])) / 2} for i, b in rows if i in want]}}
        return {"hits": {"hits": [{"_id": i, "_source": {"text": b["text"]}} for i, b in rows[:body.get("size", 10)]]}}

    def ensure_index(self, w, dim=None, emeta=None):
        name = f"{w}-g{len(self.created) + 1}"
        self.created.append(name)
        self.metas[name] = dict(emeta or {})
        indices._building[w] = name
        return True

    def activate(self, w, new_idx, row=None):
        self.published, self.pub_name = dict(self.metas[new_idx]), new_idx
        return es_publish.ACTIVATED

    def published_bodies(self) -> list:
        return self.bodies.get(self.pub_name, [])
