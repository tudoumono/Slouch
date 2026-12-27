"""次元を指定した埋め込みの送信と応答検証。"""
import base64
import io
import json
import urllib.error

import pytest

from sherpa import embed_request, embed_vectors, infinity, infinity_checks, llm

URL = "http://127.0.0.1:17997"


@pytest.fixture
def server(monkeypatch):
    sent = []
    raw = [3., 4.] + [0.] * 62

    def post(url, headers, body, timeout):
        sent.append((url, body))
        if url.endswith("/api/embed"):
            return {"embeddings": [raw]}
        if ":17998/" in url:
            raise urllib.error.HTTPError(url, 404, "", {}, io.BytesIO())
        encoded = base64.b64encode(embed_vectors.vector_to_bytes(raw)).decode()
        return {"data": [{"embedding": encoded}]}

    def open_request(request, timeout):
        body = json.loads(request.data)
        sent.append((request.full_url, body))
        rows = [{"index": i, "embedding": raw} for i in range(len(body["input"]))]
        return io.BytesIO(json.dumps({"data": rows, "model": body["model"]}).encode())

    monkeypatch.setattr(llm, "post_json", post)
    monkeypatch.setattr(llm, "urlopen_no_redirect", open_request)
    yield sent, raw
    embed_request._ollama_legacy_urls.discard("http://127.0.0.1:17998")


@pytest.mark.parametrize("port", [17997, 17998])
def test_ollama_measurement_requires_exact_response(server, port):
    sent, raw = server
    ec = {"provider": "ollama", "model": "demo", "url": f"http://127.0.0.1:{port}", "dim": None}
    assert embed_request.reach_with_failure(["test"], ec)[0]
    assert all("dimensions" not in body for _, body in sent)
    sent.clear()
    ec["requested_dim"] = 64
    assert embed_request.reach_with_failure(["test"], ec)[0]
    assert sent[-1][0].endswith("/api/embed" if port == 17998 else "/v1/embeddings")
    assert sent[-1][1]["dimensions"] == 64
    raw.append(1.)
    vectors, failure = embed_request.reach_with_failure(["test"], ec)
    assert vectors is None and failure.kind == "dimension" and failure.got_dim == 65


def test_infinity_assignment_only(server):
    sent, raw = server
    endpoint = infinity.Endpoint(URL)
    system = {"ai_assignments": {"embed": {"connection": URL, "model": "demo"}}, "infinity_embed_dim": 64}
    assert infinity_checks._infer("embed", endpoint, "demo", system) == "64次元"
    assert sent[-1][1]["dimensions"] == 64
    infinity_checks._infer("embed", endpoint, "other", system)
    infinity_checks._infer("embed", infinity.Endpoint("http://127.0.0.1:17999"), "demo", system)
    infinity.embed(endpoint, "demo", ["test"], allowed_urls=[URL], dimension=64)
    assert all("dimensions" not in body for _, body in sent[1:])
    raw.append(1.)
    with pytest.raises(infinity.InfinityError) as exc:
        infinity_checks._infer("embed", endpoint, "demo", system)
    assert exc.value.kind == "dimension"


@pytest.mark.parametrize(("model", "full"), [
    ("Qwen/Qwen3-Embedding-8B", 4096), ("Qwen3-Embedding-4B", 2560), ("qwen3-embedding:0.6b", 1024),
])
def test_qwen_prefix_is_normalized_only_from_full_response(server, model, full):
    sent, raw = server
    raw.extend([1.] * (full - len(raw)))
    vectors = infinity.embed(infinity.Endpoint(URL), model, ["test"], allowed_urls=[URL],
                             dimension=64, requested_dim=64)
    assert "dimensions" not in sent[-1][1]
    assert list(vectors[0]) == pytest.approx([.6, .8] + [0.] * 62)


def test_ollama_qwen_rejects_wrong_size_invalid_tail_and_zero_prefix(server):
    sent, raw = server
    ec = {"provider": "ollama", "model": "qwen3-embedding:8b", "url": URL, "dim": None, "requested_dim": 64}
    assert embed_request.reach_with_failure(["test"], ec)[0] is None
    raw.extend([1.] * (4096 - len(raw)))
    vectors, failure = embed_request.reach_with_failure(["test"], ec)
    assert not failure and list(vectors[0]) == pytest.approx([.6, .8] + [0.] * 62)
    assert "dimensions" not in sent[-1][1]
    assert embed_request.reach_with_failure(["test"], dict(ec, model="demo/qwen3-embedding:8b"))[0] is None
    assert sent[-1][1]["dimensions"] == 64
    raw[-1] = float("nan")
    assert embed_request.reach_with_failure(["test"], ec)[0] is None
    raw[-1] = 1.
    raw[:2] = [0., 0.]
    assert embed_request.reach_with_failure(["test"], ec)[0] is None


@pytest.mark.parametrize("dim", [True, 0, -1, 4097, "64"])
def test_invalid_request_never_sent(server, dim):
    with pytest.raises(ValueError):
        infinity.embed(infinity.Endpoint(URL), "Qwen3-Embedding-8B", ["test"], allowed_urls=[URL], requested_dim=dim)
    assert not server[0]
