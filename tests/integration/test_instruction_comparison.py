"""質問の書式（そのまま / INSTRUCTED）だけを変え、実物の Infinity で正解数・順位・時間を比べる。

資料は 1 回だけ送り、同じベクトルを両方の書式で使う。モデル・次元・送り方も同じで、違うのは質問の文だけ。
類似度は返ったベクトルから直接計算する。ES の索引・量子化・全文検索・OCR の実行は通さない（OCR の誤読は合成文で再現する）。

環境変数は `test_infinity_real_outage` と同じ 2 つ。SYNTH_CONTROL には空のディレクトリを指定する（合図のやり取りは無い）。
結果は SYNTH_CONTROL の `instruction_comparison.json` へ書く。失敗しても、そこまでの記録が残る。

合格の基準: INSTRUCTED で全問の正解が 1 位。そのままの書式の外れは比較の対象なので、記録だけして失敗にはしない。
両方とも全問正解なら合格するが、その場合は書式による改善を示したことにはならない。
"""
import statistics
import time

import pytest
import test_infinity_real_outage as outage
from test_infinity_real_outage import server  # 既存の fixture をこのファイルでも使う
from test_ocr_vector_ranking import INSTRUCTED, Report, cosine

from sherpa import infinity

STYLES = {"plain": "{}", "instructed": INSTRUCTED}
TOP = 3

# (名前, 種類, 資料の文, 質問)。答えになる資料は質問ごとに 1 つだけ
CASES = (
    ("trash", "short", "可燃ごみの収集日は月曜と木曜。", "生ごみを出せるのは何曜日か"),
    ("bulky", "short", "粗大ごみは電話で予約してから出す。", "古いソファーを捨てるにはどうすればよいか"),
    ("wifi", "short", "来客用の無線LANは受付で利用券を渡す。", "訪問者がインターネットにつなぐ方法"),
    ("key", "short", "鍵を失くしたら守衛室へ届け出る。", "入口を開けるものをなくしたときの連絡先"),

    ("invoice", "ocr", "請 求 書\nお支払期限 2O31年4月3O日\n振込手数科は貴社にてご負担くださ い",
     "代金はいつまでに払う必要があるか"),
    ("medicine", "ocr", "【用 法】1日3回 食後に服用\n1回2錠 コッブ1杯の水て\n15オ未満は服用しないこと",
     "薬を飲むタイミングと量"),
    ("extinguisher", "ocr", "消 火 器\n安全ピンを抜く → ホ一スを火元へ向ける → レバ一を握る",
     "小さな火事を自分で消す手順"),
    ("parking", "ocr", "月極駐車揚 空きあリ\n軽自動車 8,OOO円\n普通車 l2,000円",
     "車を毎月置いておく場所の料金"),

    ("flights", "table", "便名 | 行先 | 出発 | 搭乗口\nKX101 | 札幌 | 08:15 | 4\nKX205 | 福岡 | 09:40 | 7\nKX318 | 那覇 | 11:05 | 2",
     "飛行機に乗る場所と時刻"),
    ("weather", "table", "日付 | 最高気温 | 最低気温 | 降水確率\n6月3日 | 27 | 18 | 10%\n6月4日 | 22 | 17 | 90%\n6月5日 | 25 | 16 | 20%",
     "傘が必要になりそうな日"),
    ("extension", "table", "部署 | 担当業務 | 内線番号\n経理課 | 精算 | 2104\n人事課 | 採用 | 2210\n総務課 | 備品 | 2307",
     "社内の各部署へ電話をかけるときの番号"),
    ("nutrition", "table", "献立 | エネルギー(kcal) | たんぱく質(g) | 食塩相当量(g)\n親子丼 | 680 | 31 | 3.2\n野菜カレー | 720 | 18 | 2.9\n焼きそば | 590 | 20 | 4.1",
     "食事のカロリーと塩分"),

    ("bread", "paragraph",
     "イーストは温度が低いと働きが鈍り、十分なガスを出せない。仕込み水が冷たすぎたり、塩と直接触れたりすると発酵が進まず、"
     "焼き上がりが重く詰まる。室温が低い季節は、ぬるま湯を使い、発酵の時間を長めに取るとよい。",
     "パン生地がふくらまない原因"),
    ("earthquake", "paragraph",
     "強い地震を感じたら、まず机の下に入り、脚をつかんで頭を守る。棚や窓からは離れ、慌てて外へ飛び出さない。"
     "収まってから出口を確保し、エレベーターは使わずに階段で避難する。",
     "大きな揺れが来たときの身の守り方"),
    ("lease", "paragraph",
     "退去の際、日焼けによる壁紙の変色や家具の跡など、通常の使用で生じた傷みの回復は貸主が負担する。"
     "一方、借主の不注意で付けた傷や、掃除を怠ったために広がった汚れは、借主の負担とする。",
     "借りた部屋を出るときの修理費は誰が払うか"),
    ("migration", "paragraph",
     "ツバメやガンの仲間は、餌の少なくなる冬を避け、子育てに適した土地を求めて数千キロを往復する。"
     "太陽や星の位置、地磁気を手がかりに方角を知ると考えられている。",
     "鳥が季節ごとに長い距離を移動する理由"),
)
# 画像から読み取られがちな、どの質問の答えにもならない断片。長い資料を押しのけるかを見る
FRAGMENTS = ("ZEBRAFORM", "0", "承認印", "合計", "裏面につづく", "No. 3 / 12")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (outage.PORT and outage.CONTROL),
                       reason="SYNTH_INFINITY_PORT と SYNTH_CONTROL を指定したときだけ動かす"),
]


@pytest.fixture
def report(server):
    path = server.control / "instruction_comparison.json"
    assert not path.exists(), "前回の記録 instruction_comparison.json が残っています"
    data = Report(path, model=outage.MODEL, dimensions=outage.DIM)
    try:
        yield data
    finally:
        data.save()


def embed(server, texts):
    """資料も質問も同じ設定で送る。失敗は再送せず、そのまま上げる。"""
    url = f"http://127.0.0.1:{int(outage.PORT)}"
    vectors = server.embed(infinity.Endpoint(url), outage.MODEL, texts, dimension=outage.DIM, requested_dim=outage.DIM,
                           allowed_urls=[url], timeout=120)
    assert [len(vector) for vector in vectors] == [outage.DIM] * len(texts)
    return vectors


def embed_documents(server):
    documents = {name: text for name, _kind, text, _question in CASES}
    documents.update((f"fragment_{number}", text) for number, text in enumerate(FRAGMENTS))
    names, texts, vectors = list(documents), list(documents.values()), []
    for start in range(0, len(texts), outage.BATCH):
        vectors += embed(server, texts[start:start + outage.BATCH])
    return dict(zip(names, vectors, strict=True))


def ask(server, documents, query, expected):
    started = time.monotonic()
    vector, = embed(server, [query])
    seconds = time.monotonic() - started
    scores = {name: cosine(vector, document) for name, document in documents.items()}
    others = [score for name, score in scores.items() if name != expected]
    top = sorted(scores, key=scores.get, reverse=True)[:TOP]
    return {"rank": 1 + sum(score >= scores[expected] for score in others),   # 同点は外れ側に数える
            "margin": round(scores[expected] - max(others), 4),
            "top": [[name, round(scores[name], 4)] for name in top],
            "seconds": round(seconds, 4)}


def summarize(answers):
    """`answers` は {質問の名前: ask の結果}。"""
    ranks = {name: answer["rank"] for name, answer in answers.items()}
    seconds = [answer["seconds"] for answer in answers.values()]
    by_kind = {}
    for name, kind, _text, _question in CASES:
        by_kind.setdefault(kind, []).append(ranks[name] == 1)
    return {"correct": sum(rank == 1 for rank in ranks.values()), "questions": len(ranks),
            "correct_by_kind": {kind: f"{sum(hits)}/{len(hits)}" for kind, hits in by_kind.items()},
            "mean_rank": round(statistics.mean(ranks.values()), 3), "worst_rank": max(ranks.values()),
            "missed": {name: rank for name, rank in ranks.items() if rank != 1},
            "seconds_total": round(sum(seconds), 3), "seconds_median": round(statistics.median(seconds), 4)}


def test_instructed_query_finds_every_answer(server, report):
    with report.step("documents"):
        documents = embed_documents(server)
        report["documents"] = len(documents)
        embed(server, ["準備のための送信"])   # 1 件だけの送信の初回の遅れを、最初の質問の時間に入れない

    answers = report["answers"] = {style: {} for style in STYLES}
    with report.step("questions"):
        for number, (name, _kind, _text, question) in enumerate(CASES):
            # 先に送る書式を交互に替え、順番による時間の偏りを片方に寄せない
            for style in list(STYLES)[::1 if number % 2 == 0 else -1]:
                answers[style][name] = ask(server, documents, STYLES[style].format(question), name)
            report.save()

    summary = report["summary"] = {style: summarize(answers[style]) for style in STYLES}
    with report.step("verdict"):
        assert not summary["instructed"]["missed"], summary
