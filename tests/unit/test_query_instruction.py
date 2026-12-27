"""質問の埋め込みにだけ、モデルの指示文が付くこと（合成データ・通信なし）。"""
import pytest

from sherpa import scope_sel
from sherpa.es import embed_keep, search

MODEL = "Qwen/Qwen3-Embedding-8B"
INSTRUCTED = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{}"
QUESTION = "東の倉庫の在庫は?"
PROVIDERS = ["infinity", "ollama", "openai"]


def config(provider="ollama", model=MODEL):
    return {"provider": provider, "url": "http://embed.invalid:7997", "model": model, "dim": 4}


@pytest.fixture
def context(monkeypatch):
    values = {}
    monkeypatch.setattr(search.mcp_context, "current", lambda: values)
    return values


@pytest.fixture
def sent(monkeypatch, context):
    """送った文の並び。"""
    calls = []

    def embed(texts, ec, **_options):
        calls.append(list(texts))
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    monkeypatch.setattr(search.embeddings, "embed", embed)
    monkeypatch.setattr(search.embed_keep, "refs_match", lambda _stored, vectors: len(vectors) == len(embed_keep.REF_TEXTS))
    return calls


@pytest.fixture
def memo(monkeypatch):
    """同じ鍵なら送り直さないメモ。"""
    saved = {}

    def embed_memo(key, _ec, _world, make):
        if key not in saved:
            saved[key] = make()
        return saved[key]

    monkeypatch.setattr(search.es_priority, "embed_memo", embed_memo)
    return saved


@pytest.mark.parametrize("provider", PROVIDERS)
def test_instruction_is_added_to_the_question_only(sent, memo, provider):
    ec = config(provider)
    before = dict(ec)
    assert search._embed_query(QUESTION, ec, "w")
    refs = list(embed_keep.REF_TEXTS) if provider == "infinity" else []
    assert sent == [[INSTRUCTED.format(QUESTION), *refs]]
    assert ec == before


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", [
    "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-8B-GGUF", "qwen/qwen3-embedding-8b", "Qwen3-Embedding-8B",
    "qwen3-embedding:8b", " Qwen/Qwen3-Embedding-8B", "bge-m3", "text-embedding-3-small", "", None])
def test_other_model_ids_are_left_alone(sent, memo, provider, model):
    search._embed_query(QUESTION, config(provider, model), "w")
    assert sent[0][0] == QUESTION
    assert list(memo) == [QUESTION]


def test_instruction_is_not_added_twice(sent, memo):
    search._embed_query(INSTRUCTED.format(QUESTION), config(), "w")
    assert sent == [[INSTRUCTED.format(QUESTION)]]


def test_memo_key_is_the_text_that_was_sent(sent, memo):
    for question in (QUESTION, QUESTION, INSTRUCTED.format(QUESTION)):
        search._embed_query(question, config(), "w")
    assert list(memo) == [INSTRUCTED.format(QUESTION)]
    assert len(sent) == 1


def test_long_question_is_passed_whole_to_the_shared_limit(sent, memo):
    """長さの制限は `embeddings.embed` に任せ、ここでは切らない。"""
    question = "在庫" * 50_000
    search._embed_query(question, config(), "w")
    assert sent == [[INSTRUCTED.format(question)]]


def test_changed_target_is_blocked_before_sending(sent, memo, context, monkeypatch):
    context[search.mcp_context.CHECK_EMBED_ENV] = "before"
    monkeypatch.setattr(search.mcp_context, "check_embed_id", lambda _ec: "after")
    with pytest.raises(search.mcp_context.CheckEmbeddingBlocked):
        search._embed_query(QUESTION, config("infinity"), "w")
    assert sent == []


def test_paid_embedding_is_blocked_before_sending(sent, memo, context):
    context[search.mcp_context.CHECK_PAID_ENV] = "0"
    with pytest.raises(search.mcp_context.CheckEmbeddingBlocked):
        search._embed_query(QUESTION, config("openai"), "w")
    assert sent == []


@pytest.fixture
def es(monkeypatch, sent, memo):
    """ES へ送った本文の並び。範囲の絞り込みは固定の 1 節にする。"""
    bodies = []
    hit = {"_id": "1", "_score": 1.0, "_source": {"doc_id": "stock.xlsx", "chunk_id": "c1", "line": 3, "text": "東 在庫 12"}}

    def request(_world, body):
        bodies.append(body)
        return {"hits": {"hits": [hit]}}

    for owner, name, value in (
            (search.sources, "excluded", frozenset()), (search.base, "available", True),
            (search.path_rules, "rules_for", None), (search.base, "_settings", {}),
            (search.base, "_embed_system_settings_snapshot", {}),
            (search.reading, "index_meta_read", ({"dim": 4}, False)),
            (search.embeddings, "cfg", config()), (search.embeddings, "vector_to_es_bytes", [1, 2, 3, 4]),
            (search.es_publish, "embed_feature_matches", True), (search.layer_mod, "es_filter", None)):
        monkeypatch.setattr(owner, name, lambda *_a, _value=value, **_k: _value)
    monkeypatch.setattr(search.es_priority, "scope_filters", lambda *_a: [{"term": {"scopes": "倉庫"}}])
    monkeypatch.setattr(search, "_search_req", request)
    return bodies


def test_hybrid_keeps_the_original_question_for_bm25(es, sent):
    hits, reason = search.search("w", QUESTION, scope_sel.ALL, k=5, _prio_only=False)
    assert reason is None
    assert sent == [[INSTRUCTED.format(QUESTION)]]
    bm25, knn = es
    assert bm25["query"]["bool"]["must"][0]["multi_match"]["query"] == QUESTION
    assert "Instruct:" not in repr(es)
    assert bm25["query"]["bool"]["filter"] == knn["query"]["knn"]["filter"] == [{"term": {"scopes": "倉庫"}}]
    assert [(h["doc_id"], h["chunk_id"], h["line"], h["text"]) for h in hits] == [("stock.xlsx", "c1", 3, "東 在庫 12")]


def test_bm25_only_search_does_not_embed(es, sent):
    _hits, reason = search.search("w", QUESTION, scope_sel.ALL, k=5, vector=False, _prio_only=False)
    assert reason is None and sent == []
    assert es[0]["query"]["bool"]["must"][0]["multi_match"]["query"] == QUESTION


def test_vector_only_search_uses_the_instruction(es, sent):
    hits, reason = search.search_knn_only("w", QUESTION, scope_sel.ALL, k=5, _prio_only=False)
    assert reason is None and [h["doc_id"] for h in hits] == ["stock.xlsx"]
    assert sent == [[INSTRUCTED.format(QUESTION)]]
    assert "Instruct:" not in repr(es)
