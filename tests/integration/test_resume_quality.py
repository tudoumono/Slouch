"""空き不足で止まった初回登録を行数・次元の 4 条件で再開し、出典行・意味検索の順位・速度・再送・使用量を実サービスで比べる。

`SYNTH_OLLAMA_PORT` があるときだけ、`http://127.0.0.1:<port>` の実 Ollama へ製品の経路で送る（モデルの応答は差し替えない）。
差し替えるのは、システム設定の読み取り・ES の空きの報告・保存の間隔だけ。実測は `[resume-quality]` の行に出す（`-s` で見る）。
条件どうしの優劣と、見積と実測の差は記録だけして、合否にしない。
"""
import json
import os
import re
import statistics
import threading
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, embed_config, embed_request, embed_vectors, llm, scope_sel, store, worlds
from sherpa.es import base, checkpoints, embed_cache, embed_fill, embed_keep, indices, missing_vectors, search
from sherpa.ingest import background
from sherpa.publication import binding, runtime, state
from tests.integration.test_deferred_registration import write_note

MODEL = "qwen3-embedding:8b"
ROWS, DIM = 20, 256
CONDITIONS = [(20, 256), (50, 256), (20, 128), (50, 128)]
FLUSH = 3              # 既定の 500 件では全文が 1 まとまりに収まり、途中まで保存した状態を作れない
SEARCH_K = 20          # ベクトルの総数より多くし（`embedded_inputs` で確かめる）、正解の順位を必ず得る
SAMPLE_SECONDS = 0.1
STATS_REFRESH_SECONDS = 11   # ES は索引の大きさの統計を既定で 10 秒使い回す
NOTES = (3, 14, 25, 36, 47, 58)

# 分野|対象|前期の状況|後期の状況[|問い|答えの期（0=前期・1=後期）]
# 前期を先に 50 行、後期を続けて 50 行並べる。同じ対象の紛らわしい行が、20 行でも 50 行でも別のまとまりに入る。
LEDGER = """
空調|会議室の冷房|設定温度まで下がらず室内が蒸し暑い|吹出口から水滴が落ちて机が濡れる|部屋がちっとも涼しくならないという苦情|0
空調|食堂の換気扇|回転が弱く煙が外へ抜けない|羽根が枠に当たり大きな音がする
空調|事務室の加湿器|給水しても霧が出ず空気が乾く|白い粉が周囲の棚に付着する|湿り気を与える機械のまわりに粉っぽい汚れが積もる|1
空調|玄関の暖房機|点火せず冷たい風だけが出る|電源を切っても温風が止まらない
空調|空調の操作盤|表示が消えて操作を受け付けない|時計がずれて早朝に動き出す
給排水|洗面所の蛇口|閉めても水が細く垂れ続ける|お湯側をひねっても水しか出ない|栓を締めてもぽたぽた止まらない|0
給排水|厨房の排水口|流れが悪く床に水があふれる|下水の臭いが上がってくる|調理場で嫌なにおいが立ちのぼる|1
給排水|屋上の受水槽|水位計が満水のまま変わらない|点検口のふたの鍵が壊れている
給排水|便所の洗浄弁|流した後も水が止まらない|水量が少なく紙が残る
給排水|中庭の散水栓|冬の寒さで管が破裂した|ホースの継ぎ目から水が漏れる
電気|廊下の照明|点いたり消えたりを繰り返す|人がいなくても一晩中点いている|誰もいないのに明かりがつきっぱなしで無駄になっている|1
電気|事務室の差込口|差すと火花が出て焦げた跡がある|差込みがゆるく抜け落ちる|プラグを入れた瞬間にバチッと光って黒く焼けた|0
電気|分電盤|雨の日に漏電で遮断器が落ちる|回路の名札がなく系統が分からない
電気|非常用の発電機|試運転で始動しない|燃料の残りが半分を切っている
電気|入退室の電気錠|札をかざしても解錠しない|閉めても施錠されず開いてしまう
情報機器|共用の印刷機|紙が途中で詰まり出てこない|印字がかすれて文字が読めない|出力した書類の字が薄くて判読できない|1
情報機器|社内の無線通信|会議中に何度も切断される|来客用の合言葉が古いままになっている|打合せの最中にネットがぶつぶつ途切れる|0
情報機器|貸出用の端末|電池が膨らみ蓋が閉まらない|更新が終わらず起動に時間がかかる
情報機器|共有の保管領域|容量が足りず保存に失敗する|退職者が今も閲覧できる
情報機器|電子メール|添付が大きく送信できない|取引先を装う不審な連絡が届いた
車両|配送用の軽貨物車|制動時に高い音が鳴り止まりにくい|荷室の扉が走行中に開きかけた|ブレーキの効きが悪く危ないと感じた車|0
車両|役員用の乗用車|車検の期限が来月に迫る|助手席の窓が下がったまま戻らない
車両|構内の運搬車|充電しても半日で動かなくなる|後退の警告音が鳴らない|バックするときに周囲へ知らせるブザーが無音になった|1
車両|来客用の駐車場|区画の白線が消えて見えない|無断で停める車が増えた
車両|通勤の送迎便|朝の便が満員で乗れない人が出た|停留所の時刻表が古い
労務|有給休暇|申請が承認されないまま日が過ぎた|年五日の取得に届かない社員がいる|休みを願い出たのに上司の返事がなく放置されている|0
労務|時間外勤務|月の上限を超えそうな部署がある|打刻の漏れで集計が合わない|出退勤の記録忘れのせいで勤務時間の計算が食い違う|1
労務|健康診断|再検査の案内を受けて未受診のまま|夜勤者の予約枠が足りない
労務|育児休業|復職後の短時間勤務を希望している|代わりの要員が決まっていない
労務|新入社員の研修|配属先の指導役が決まらない|教材の内容が旧制度のまま
経理|出張の精算|領収書をなくして金額を証明できない|宿泊費が規程の上限を超えた|レシートを紛失し支払った額を示せない|0
経理|取引先への支払|振込先の口座番号が誤っていた|同じ請求に二度支払った|一つの請求書に対して重複して送金してしまった|1
経理|備品の購入|見積を一社からしか取っていない|納品書と数量が合わない
経理|固定資産の台帳|廃棄した機械が残っている|耐用年数の登録が誤っている
経理|売掛金|期日を過ぎても入金がない|入金の名義が違い照合できない
食堂|昼食の献立|小麦を含む料理の表示が抜けていた|揚げ物が多く野菜が少ない|アレルギーの原因になる食材の注意書きが漏れた|0
食堂|冷蔵の保管庫|庫内の温度が十度まで上がった|期限切れの牛乳が奥に残っていた|古くなった乳製品が捨てられずに置いてあった|1
食堂|食器の洗浄機|すすぎ後も泡が残る|洗い上がりに油の膜が付く
食堂|配膳の行列|正午に集中し二十分待ちになる|支払機が一台止まり列が伸びた
食堂|残飯の処理|回収の業者が来ず容器があふれた|分別されず割り箸が混じる
防災|非常口|荷物が積まれ通り抜けられない|誘導灯の片側が消えている|避難する扉の前に物が置かれてふさがっている|0
防災|消火器|使用の期限を過ぎている|置き場所の標識が外れている
防災|火災の感知器|調理の湯気で誤って作動した|電池切れの警告が鳴り続ける|火事でもないのに料理の蒸気で警報が鳴った|0
防災|備蓄の飲料水|人数に対して三日分に足りない|保管場所が浸水の想定区域にある|大雨で水につかる恐れのある所に非常用の水を置いている|1
防災|安否の確認訓練|返信が半数にとどまった|連絡網に異動前の番号が残る
資料室|貸出の図書|返却の期限を半年過ぎている|頁が破れて読めない箇所がある|借りた本がいつまでも戻ってこない|0
資料室|保存の文書箱|湿気でかびが生えた|保存の年限を過ぎても廃棄していない
資料室|契約書の原本|所定の棚に見当たらない|押印のない写しが混じっていた|大切な取り決めの書面が行方不明になっている|0
資料室|閲覧の席|私語が多く集中できない|利用の予約が重なった
資料室|検索の目録|書名の誤りで見つからない|新着の登録が一か月遅れている
"""
ENTRIES = [line.split("|") for line in LEDGER.strip().splitlines()]
# 管理番号の数字は、セルの行番号と重ならない範囲にする（別の行に当たった誤りを見落とさない）
RECORDS = {f"QK{5000 + half * len(ENTRIES) + i}": (entry[0], entry[1], entry[2 + half])
           for half in (0, 1) for i, entry in enumerate(ENTRIES)}
SHEET_ROW = {marker: number for number, marker in enumerate(RECORDS, 2)}   # 1 行目は見出し
QUERIES = [(entry[4], f"QK{5000 + int(entry[5]) * len(ENTRIES) + i}") for i, entry in enumerate(ENTRIES) if len(entry) == 6] + [
    ("地下にある、物を乾かす設備を見回った記録", "DELTA047A"),
    ("重さを量る機器を建物のいちばん上で確かめた記録", "DELTA058A"),
    ("予備の電源設備を南側の建物で点検した記録", "DELTA014A"),
]
FIRST_VECTORS = len(NOTES) + len(RECORDS) // ROWS   # 識別子のある入力だけの数。これより少なければ、必ず未保存が残る
find_markers = re.compile(r"QK5\d{3}|DELTA\d{3}A").findall
# 資料の本文でない送信。ここに無い文は、識別子が無くても全部本文として数える（表の外の断片は識別子を持たない）
FIXED_TEXTS = frozenset({*embed_keep.REF_TEXTS, embed_request._CONTROL_TEXT, "dimension probe"})


def show(label, /, **values):
    print(f"[resume-quality] {label} " + json.dumps(values, ensure_ascii=False, default=str), flush=True)


def write_ledger(root):
    import openpyxl

    book = openpyxl.Workbook()
    book.active.append(["管理番号", "分野", "対象", "状況"])
    for marker, values in RECORDS.items():
        book.active.append([marker, *values])
    book.save(root / "ledger.xlsx")
    book.close()


@dataclass
class Bench:
    """1 条件ぶんの登録先と、送信・停止の記録。"""
    world: str
    url: str
    system: dict
    client: TestClient = field(default_factory=lambda: TestClient(api.app))
    stage: str = "prepare"
    calls: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)   # {キャッシュのキー: (入力の全文, 次元)}
    unexpected: list = field(default_factory=list)
    stops: list = field(default_factory=list)
    low: bool = False

    def sent(self, stage, *, failed=False):
        """その段で送った本文の全件。成功した送信だけか、`failed` なら失敗した送信だけ。"""
        return [text for call in self.calls if call["stage"] == stage and call["ok"] is not failed
                for text in call["texts"] if text not in FIXED_TEXTS]

    def counts(self, stage):
        calls = [call for call in self.calls if call["stage"] == stage]
        bodies = [call for call in calls if not FIXED_TEXTS.issuperset(call["texts"])]
        texts = self.sent(stage)
        return {"requests": len(calls), "failed_requests": sum(not call["ok"] for call in calls),
                "body_requests": len(bodies), "body_texts": len(texts),
                "unmarked_texts": sum(not find_markers(text) for text in texts), "repeated_in_run": len(texts) - len(set(texts)),
                "model_seconds": round(sum(call["seconds"] for call in bodies), 2)}


def cached_vectors(world):
    """キャッシュに保存済みの `{キー: ベクトルのバイト列}`。DB がまだ無い・開けないなら None。"""
    conn = embed_cache._embed_cache_connect(world, create=False)
    if conn is None:
        return None
    with closing(conn):
        return dict(conn.execute(f"SELECT key, vec FROM {conn.table}").fetchall())


def windows(texts):
    """入力を実際に送る単位（長い入力だけが分かれる）へ直した `{文: 回数}`。"""
    return Counter(part for text in texts for part in embed_vectors._utf8_windows(text))


def record_inputs(monkeypatch, bench):
    """キャッシュのキーから入力の全文へは戻せないので、製品がキーを作るときの対応を控える（値は変えない）。"""
    real_key = embed_cache._chunk_key

    def chunk_key(ec, text):
        key = real_key(ec, text)
        bench.inputs[key] = text, ec["dim"]
        return key

    monkeypatch.setattr(embed_cache, "_chunk_key", chunk_key)


def record_sends(monkeypatch, bench):
    """実際の送信を通したまま記録し、許可した Ollama のほかへは送らせない。"""
    real_post, real_open = llm.post_json, llm.urlopen_no_redirect

    def refuse(target):
        bench.unexpected.append(str(target))   # 製品が例外を失敗として扱っても、最後の確認で見つける
        raise AssertionError("想定外の送信先")

    def post(endpoint, headers, body, *args, **kwargs):
        if endpoint not in (bench.url + "/v1/embeddings", bench.url + "/api/embed") or body.get("model") != MODEL:
            refuse(endpoint)
        call = {"stage": bench.stage, "texts": list(body["input"]), "ok": False, "seconds": 0.0}
        bench.calls.append(call)
        started = time.monotonic()
        try:
            result = real_post(endpoint, headers, body, *args, **kwargs)
            call["ok"] = True
            return result
        finally:
            call["seconds"] = time.monotonic() - started

    def open_url(request, *args, **kwargs):
        target = str(getattr(request, "full_url", request))
        if not target.startswith(bench.url + "/"):
            refuse(target)
        return real_open(request, *args, **kwargs)

    monkeypatch.setattr(llm, "post_json", post)
    monkeypatch.setattr(llm, "urlopen_no_redirect", open_url)


def inject_low_space(monkeypatch, bench):
    """表のまとまりを含む一部だけが保存された区切りで、ES の空きを 1 バイトと報告させる。"""
    real_free, real_check = indices._es_free_bytes, checkpoints._check_space

    def check_space(name, *, embedding):
        if name == bench.world and embedding and not bench.stops and (background.in_run() or background.in_followup()):
            table = any("QK5" in text for text in bench.sent("first"))
            if table and 0 < len(cached_vectors(name) or ()) < FIRST_VECTORS:
                bench.low = True
        try:
            return real_check(name, embedding=embedding)
        except background.LowDiskStop as exc:
            bench.stops.append(exc.free_bytes)
            raise

    monkeypatch.setattr(indices, "_es_free_bytes", lambda *a, **kw: 1 if bench.low else real_free(*a, **kw))
    monkeypatch.setattr(checkpoints, "_check_space", check_space)


class Usage:
    """この資料フォルダの ES の索引と埋め込みキャッシュの大きさを、処理と並行して測り続ける。"""

    def __init__(self, world):
        self.names = ",".join(base.physical_index(name) + "*" for name in (world, "publication:B:" + world))
        self.cache = embed_cache._embed_cache_db_path(world)
        self.samples, self.misses = [], 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def read(self):
        """今の大きさ（バイト）。読めなければ例外にする（0 とみなさない）。"""
        stats = base._req("GET", f"/{self.names}/_stats/store,translog?expand_wildcards=all")
        if not indices.complete_response(stats):
            raise RuntimeError("ES の統計が一部しか返らない")
        totals = [index["total"] for index in stats["indices"].values()]
        store_size = sum(total["store"]["size_in_bytes"] for total in totals)
        translog = sum(total["translog"]["size_in_bytes"] for total in totals)
        rows = base._req("GET", f"/_cat/segments/{self.names}?format=json&bytes=b&h=index,size")
        segments = sum(int(row["size"]) for row in rows)
        cache = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                cache += self.cache.with_name(self.cache.name + suffix).stat().st_size
            except FileNotFoundError:   # WAL は最後の接続が閉じると消える
                continue
        # 統計の使い回しで store が古い間は、その場で数えられるセグメントの合計のほうが大きくなる
        es = max(store_size, segments) + translog
        return {"store": store_size, "segments": segments, "translog": translog, "es": es, "cache": cache, "total": es + cache}

    def _watch(self):
        while not self._stop.wait(SAMPLE_SECONDS):
            try:
                self.samples.append(self.read())
            except Exception:
                self.misses += 1

    def __enter__(self):
        self.samples.append(self.read())
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def report(self):
        """開始時・ピーク・完了時。ピークは項目ごとの最大（標本の間の山は見えないので下限）。"""
        time.sleep(STATS_REFRESH_SECONDS)
        done = self.read()
        samples = [*self.samples, done]
        return {"before": samples[0], "peak": {key: max(sample[key] for sample in samples) for key in done}, "done": done,
                "samples": len(samples), "failed_samples": self.misses}


def run(bench, stage, path, payload, accepted):
    """受付からキューの処理まで通し、(取り込みの状態, 秒) を返す。"""
    bench.stage = stage
    started = time.monotonic()
    response = bench.client.post(path, json=payload)
    if response.status_code not in accepted:
        pytest.fail(f"{stage} が受け付けられない: {response.status_code} {response.text}")
    drain_ingest_queue()
    seconds = round(time.monotonic() - started, 2)
    bench.stage = "idle"
    record = next(r for r in store.list_ingest_runs(bench.world) if r["id"] == response.json()["run_id"])
    show(stage, world=bench.world, status=record["status"], seconds=seconds, sent=bench.counts(stage),
         flags=(record.get("extraction_snapshot") or {}).get("flags"))
    return record["status"], seconds


def read_plan(bench, rows, dim):
    """再開の見積を取り、契約の形と、モデルへ送らないことを確かめて (計画, 選ぶ条件の見積) を返す。"""
    bench.stage = "plan"
    response = bench.client.get(f"/worlds/{bench.world}/resume-plan", params={"rows": rows, "dim": dim})
    bench.stage = "idle"
    assert response.status_code == 200, response.text
    plan = response.json()
    show("plan", **{key: value for key, value in plan.items() if key != "token"})
    assert plan["eligible"] is True, plan["reason"]
    assert isinstance(plan["token"], str) and plan["token"]
    assert not [call for call in bench.calls if call["stage"] == "plan"], "見積でモデルへ送った"
    options = {(option["rows"], option["dim"]): option for option in plan["options"]}
    assert set(CONDITIONS) <= options.keys()
    for option in options.values():
        for key in ("inputs", "reused", "recompute", "peak_bytes", "final_bytes", "free_bytes", "margin_bytes"):
            assert option[key] is None or type(option[key]) is int, (key, option)
            assert key == "margin_bytes" or option[key] is None or option[key] >= 0, (key, option)
        assert type(option["allowed"]) is bool and isinstance(option["warnings"], list)
    chosen = options[rows, dim]
    assert chosen["allowed"], chosen
    return plan, chosen


def sheet_rows(locator):
    return [int(number) for number in re.findall(r"\d+", locator["cell_range"])]


def embedded_inputs(index, rows):
    """索引でベクトルを持つ入力の全文の集合。識別子のある入力は過不足なく、無い入力は台帳の表の外の断片だけであることを確かめる。"""
    found = base._req("POST", f"/{index}/_search", {
        "size": 1000, "track_total_hits": True, "_source": ["doc_id", "text", "vector_text"],
        "query": {"exists": {"field": "embedding"}}})["hits"]
    inputs = [(hit["_source"]["doc_id"], hit["_source"].get("vector_text") or hit["_source"]["text"]) for hit in found["hits"]]
    assert found["total"]["value"] == len(inputs) < SEARCH_K
    records = list(RECORDS)
    expected = [*(tuple(records[start:start + rows]) for start in range(0, len(records), rows)),
                *((f"DELTA{number:03}A",) for number in NOTES)]
    marked = Counter(tuple(sorted(set(find_markers(text)))) for _doc, text in inputs if find_markers(text))
    assert marked == Counter(expected)
    unmarked = [(doc, text) for doc, text in inputs if not find_markers(text)]
    show("unmarked_inputs", rows=rows, inputs=[{"doc": doc, "text": text[:200]} for doc, text in unmarked])
    for doc, text in unmarked:
        assert "ledger.xlsx" in doc and text.strip(), (doc, text)
        assert not [marker for marker, values in RECORDS.items() if values[2] in text], f"識別子の欠けた行がある: {text}"
    return {text for _doc, text in inputs}


def check_index(world, rows, dim):
    """公開した索引の次元・まとまり・欠落と、全行の出典位置・本文を確かめ、({識別子: 断片}, ベクトルを持つ入力) を返す。"""
    assert indices._index_meta(world)["dim"] == dim
    assert missing_vectors.count_missing_vectors(world) == 0
    index = base._index(world)
    inputs = embedded_inputs(index, rows)
    found = base._req("POST", f"/{index}/_search", {"size": 1000, "track_total_hits": True})["hits"]
    sources = [hit["_source"] for hit in found["hits"]]
    assert found["total"]["value"] == len(sources)
    seen = Counter(marker for source in sources for marker in set(find_markers(source["text"])))
    assert seen == Counter([*RECORDS, *(f"DELTA{number:03}A" for number in NOTES)])
    chunks = {marker: source for source in sources for marker in find_markers(source["text"])}
    grouped = [source for source in sources if source.get("row_group")]
    groups = [source["row_group"]["chunk_ids"] for source in grouped if "QK5" in source["vector_text"]]
    record_ids = {chunks[marker]["chunk_id"] for marker in RECORDS}
    assert sorted(map(len, groups)) == [rows] * (len(RECORDS) // rows)
    assert sorted(cid for group in groups for cid in group) == sorted(chunks[marker]["chunk_id"] for marker in RECORDS)
    # 見出しと段落などの本文のまとまりには、表の行が混じらない
    assert all(record_ids.isdisjoint(source["row_group"]["chunk_ids"]) for source in grouped if "QK5" not in source["vector_text"])
    for marker, values in RECORDS.items():
        assert "ledger.xlsx" in chunks[marker]["doc_id"]
        assert set(sheet_rows(chunks[marker]["locator"])) == {SHEET_ROW[marker]}, marker
        assert all(value in chunks[marker]["text"] for value in values), marker
    for number in NOTES:
        assert f"note-{number:03}.docx" in chunks[f"DELTA{number:03}A"]["doc_id"]
    return chunks, inputs


def check_resent(bench, stopped, after, wanted, dim):
    """再開で送った全件が、停止時のキャッシュに無かった入力と過不足なく一致し、保存済みの分は同じ値のまま使われたことを確かめる。
    `stopped`・`after` は停止時・公開後のキャッシュ、`wanted` は公開した索引でベクトルを持つ入力。"""
    saved = {bench.inputs[key] for key in stopped}
    reused = {text for text in wanted if (text, dim) in saved}
    lacking = wanted - reused
    sent, needed = Counter(bench.sent("resume")), windows(lacking)
    result = {"cached_at_stop": len(stopped), "vectors": len(wanted), "reused": len(reused), "recomputed": len(lacking),
              "resent": sum((sent & windows(reused)).values()),
              "sent_but_unsaved": sum((Counter(bench.sent("first")) - windows(text for text, _dim in saved)).values())}
    show("reuse", **result, sent=sum(sent.values()), unsent=[text[:80] for text in needed - sent],
         extra=[text[:80] for text in sent - needed])
    assert result["resent"] == 0, "保存済みの入力を送り直した"
    assert sent == needed, "送った入力が、停止時のキャッシュに無かった分と一致しない"
    assert set(bench.sent("resume", failed=True)) <= needed.keys(), "失敗した送信に、送る必要の無い入力がある"
    held = {key for key in after if key in bench.inputs and bench.inputs[key][1] == dim and bench.inputs[key][0] in wanted}
    assert {bench.inputs[key][0] for key in held} == wanted, "公開した入力のベクトルがキャッシュに無い"
    kept = {key for key in stopped if bench.inputs[key][1] == dim and bench.inputs[key][0] in reused}
    assert all(after.get(key) == stopped[key] for key in kept), "保存済みのベクトルが変わった"
    return result


def locate(hits, answer):
    """正解の行を含む最初のヒットの (順位, そこまでに読む行・段落の数, ヒット)。無ければ None。"""
    read = 0
    for rank, hit in enumerate(hits, 1):
        ids = hit.get("row_group_chunk_ids") or [hit["chunk_id"]]
        read += len(ids)
        if hit["doc_id"] == answer["doc_id"] and answer["chunk_id"] in ids:
            return rank, read, hit
    return None


def summarize_ranks(found):
    return {"top1": sum(rank == 1 for rank, _read, _hit in found), "top3": sum(rank <= 3 for rank, _read, _hit in found),
            "mrr": round(statistics.mean(1 / rank for rank, _read, _hit in found), 3),
            "read_rows": round(statistics.mean(read for _rank, read, _hit in found), 1)}


def evaluate(world, chunks):
    """言い換えた質問で、意味検索だけと語句併用の順位を測る。意味検索のヒットは、示した範囲と本文に正解の行があることも確かめる。"""
    semantic, hybrid, margins, seconds, candidates = [], [], [], [], 0
    for query, marker in QUERIES:
        started = time.monotonic()
        hits, reason = search.search_knn_only(world, query, scope_paths=scope_sel.ALL, k=SEARCH_K)
        seconds.append(time.monotonic() - started)
        assert reason is None and hits, (query, reason)
        got = locate(hits, chunks[marker])
        assert got, query
        rank, _read, hit = got
        if marker in RECORDS:
            cells = sheet_rows(hit["locator"])
            assert min(cells) <= SHEET_ROW[marker] <= max(cells), (query, hit["locator"])
            line, = [line for line in hit["text"].splitlines() if marker in line]
            assert all(value in line for value in RECORDS[marker]), line
        margin = hit["score"] - max((other["score"] for other in hits if other is not hit), default=0.0)
        both, reason = search.search(world, query, scope_paths=scope_sel.ALL, k=SEARCH_K)
        assert reason is None and both, (query, reason)
        fused = locate(both, chunks[marker])
        assert fused, query
        show("query", query=query, answer=marker, rank=rank, first=find_markers(hits[0]["text"])[:1],
             margin=round(margin, 4), hybrid_rank=fused[0])
        semantic.append(got)
        hybrid.append(fused)
        margins.append(margin)
        candidates = max(candidates, len(hits))
    chance = sum(1 / rank for rank in range(1, candidates + 1)) / candidates
    return {"queries": len(QUERIES), "candidates": candidates, "chance_mrr": round(chance, 3),
            "semantic": summarize_ranks(semantic), "hybrid": summarize_ranks(hybrid),
            "margin_mean": round(statistics.mean(margins), 4), "search_seconds_median": round(statistics.median(seconds), 3)}


def cleanup(world):
    data = state.read(world)
    if data:
        for slot in (data["live"], data["standby"]):
            if slot and slot["slot"] == "B":
                runtime.delete(world, slot)
    if store.get_world(world):
        worlds.delete(world)
    state.clear(world, unregistered=True)


@pytest.fixture(scope="module")
def comparison():
    """条件ごとの実測を集め、最後に並べて出す。途中で落ちた条件は未測定と示す。"""
    measured = {}
    yield measured
    if measured:
        show("conditions", model=MODEL, first={"rows": ROWS, "dim": DIM}, flush_chunks=FLUSH, table_rows=len(RECORDS),
             notes=len(NOTES), sample_seconds=SAMPLE_SECONDS)
        for rows, dim in CONDITIONS:
            show("comparison", rows=rows, dim=dim, **measured.get((rows, dim), {"result": "未測定"}))


@pytest.fixture
def bench(auth_disabled, monkeypatch, tmp_path):
    port = os.environ.get("SYNTH_OLLAMA_PORT", "").strip()
    if not port:
        pytest.skip("SYNTH_OLLAMA_PORT が無いので、実 Ollama での検収をしない")
    assert re.fullmatch(r"[0-9]{1,5}", port) and 0 < int(port) < 65536, "SYNTH_OLLAMA_PORT がポート番号でない"
    host = f"127.0.0.1:{int(port)}"
    system = {"ollama_url": "http://" + host, "ollama_allowlist": [host], "embed_provider": "ollama",
              "model_catalog": {"ollama": {"embed": {"allowed": [MODEL], "default": MODEL}}},
              "ollama_embed_dim": DIM, "embed_table_max_rows": ROWS,
              # 遅い計算機で待ち時間切れによる送り直しや語句だけへの切り替えが混じると、条件を比べられない
              "embed_request_timeout_s": 600, "search_embed_timeout_s": 120}
    bench = Bench("test_resumeq_" + uuid4().hex[:12], "http://" + host, system)
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(embed_config, "_ollama_dim_cache", {})
    monkeypatch.setattr(embed_config, "_ollama_dim_failed", {})
    monkeypatch.setattr(embed_fill, "_EMBED_FLUSH_CHUNKS", FLUSH)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    record_sends(monkeypatch, bench)
    record_inputs(monkeypatch, bench)
    inject_low_space(monkeypatch, bench)
    assert base.available(), "実 ES に届かない"
    llm.assert_ollama_url_allowed(bench.url, system_settings=system)
    # モデルの読み込みもここで済ませ、最初の条件だけ遅く測られるのを防ぐ
    if embed_config.ollama_embed_dim(bench.url, MODEL, timeout_s=600, requested_dim=DIM) != DIM:
        pytest.fail(f"実 Ollama（{host}）の {MODEL} からベクトルを取れない")
    try:
        yield bench
    finally:
        bench.low = False
        cleanup(bench.world)


@pytest.mark.slow
@pytest.mark.parametrize("rows, dim", CONDITIONS, ids=[f"rows{rows}_dim{dim}" for rows, dim in CONDITIONS])
def test_resume_quality(bench, comparison, tmp_path, rows, dim):
    world = bench.world
    root = tmp_path / "docs"
    root.mkdir()
    write_ledger(root)
    for number in NOTES:
        write_note(root, number)

    status, first_seconds = run(bench, "first", "/worlds", {"path": str(root), "world_id": world}, (200, 202))
    assert bench.low, f"本文の一部だけを保存した状態で、空きを確かめる区切りに届かなかった: {status} {bench.counts('first')}"
    assert bench.stops == [1] and not status.startswith("auto_published")
    stopped = cached_vectors(world)
    assert stopped and len(stopped) < FIRST_VECTORS
    assert stopped.keys() <= bench.inputs.keys(), "どの入力のものか分からないベクトルがキャッシュにある"
    saved = {bench.inputs[key] for key in stopped}
    assert {saved_dim for _text, saved_dim in saved} == {DIM}
    assert not windows(text for text, _dim in saved) - Counter(bench.sent("first")), "送っていない入力がキャッシュにある"
    bench.low = False

    plan, estimate = read_plan(bench, rows, dim)
    with Usage(world) as usage:
        status, seconds = run(bench, "resume", f"/worlds/{world}/resume-plan",
                              {"rows": rows, "dim": dim, "token": plan["token"], "confirm_cost": True}, (202,))
        used = usage.report()
    assert status.startswith("auto_published")
    assert used["before"]["cache"] > 0 and used["done"]["es"] > 0

    with binding.select(world, state.read(world)["live"]):
        chunks, wanted = check_index(world, rows, dim)
        # 表の行数を変えると束の本文が変わる。それ以外の保存済みの入力は、公開した索引でも同じ本文のまま使われる
        assert {text for text, _dim in saved if rows == ROWS or "QK5" not in text} <= wanted
        reuse = check_resent(bench, stopped, cached_vectors(world) or {}, wanted, dim)
        bench.stage = "search"
        quality = evaluate(world, chunks)
        bench.stage = "idle"

    comparison[rows, dim] = {
        "seconds": {"first_until_stop": first_seconds, "resume": seconds}, "sent": bench.counts("resume"),
        "cache_reuse": reuse, "bytes": used, "quality": quality,
        "estimate": {key: estimate[key] for key in ("inputs", "reused", "recompute", "peak_bytes", "final_bytes", "warnings")},
        "actual": {"inputs": reuse["vectors"], "reused": reuse["reused"], "recompute": reuse["recomputed"],
                   "peak_bytes": used["peak"]["total"] - used["before"]["total"],
                   "final_bytes": used["done"]["total"] - used["before"]["total"]}}
    show("measured", rows=rows, dim=dim, **comparison[rows, dim])

    assert quality["semantic"]["mrr"] > quality["chance_mrr"], "意味検索の順位が、でたらめに並べた場合を上回らない"
    after = bench.client.get(f"/worlds/{world}/resume-plan")
    assert after.status_code == 200 and after.json()["eligible"] is False, after.text
    assert bench.stops == [1] and bench.unexpected == []
