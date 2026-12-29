"""Clients for learned models (against scripted endpoints) and the scoring of the question set."""
import importlib.util
import json
import re
from pathlib import Path

import httpx
import pytest

from ragsvc.app import make_embedder, make_llm
from ragsvc.config import Settings
from ragsvc.embeddings import HashingEmbedder, OpenAICompatEmbedder
from ragsvc.evaluation import load_benchmark
from ragsvc.llm import REFUSAL, ExtractiveStubLLM, LLMError, OpenAICompatLLM
from ragsvc.models import Hit
from ragsvc.rerank import CrossEncoderReranker

spec = importlib.util.spec_from_file_location("eval_models", Path(__file__).resolve().parents[1] / "scripts" / "eval_models.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def scripted(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://x")


async def test_questions_and_passages_get_their_own_prefix():
    seen = []

    def handler(req):
        texts = json.loads(req.content)["input"]
        seen.extend(texts)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]})

    e = OpenAICompatEmbedder("http://x", "m", None, 2, client=scripted(handler), query_prefix="q: ", document_prefix="d: ")
    await e.embed(["a", "b"])
    await e.embed_query("c")
    assert seen == ["d: a", "d: b", "q: c"]


async def test_llm_retries_overload_hides_thinking_and_sends_the_effort():
    bodies, codes = [], [503, 200]

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(codes.pop(0), json={"choices": [{"message": {"content": "<think>hm</think>\nFour [1]."}}]})

    llm = OpenAICompatLLM("http://x", "m", client=scripted(handler), reasoning_effort="none")
    assert (await llm.chat([])).content == "Four [1]." and len(bodies) == 2 and bodies[0]["reasoning_effort"] == "none" and bodies[0]["max_tokens"] == 500
    codes[:] = [400, 200]
    with pytest.raises(LLMError):
        await llm.chat([])
    assert codes == [200]                                       # a wrong request is not repeated


async def test_cross_encoder_orders_by_the_pair_score():
    hits = [Hit(chunk_id=i, document_id=i, source="s", content=t, score=0) for i, t in enumerate(["b", "ccc", "aa"])]
    rr = CrossEncoderReranker(score=lambda q, texts: [len(t) for t in texts])
    out = await rr.rerank("q", hits, 2)
    assert [h.content for h in out] == ["ccc", "aa"] and out[0].score == 3 and await rr.rerank("q", [], 2) == []


def test_settings_choose_the_models():
    assert isinstance(make_embedder(Settings()), HashingEmbedder) and isinstance(make_llm(Settings()), ExtractiveStubLLM)
    s = Settings(embed_base_url="http://x", embed_dim=768, embed_query_prefix="q: ", llm_base_url="http://x", llm_reasoning_effort="none")
    e, m = make_embedder(s), make_llm(s)
    assert isinstance(e, OpenAICompatEmbedder) and (e.dim, e.query_prefix) == (768, "q: ")
    assert isinstance(m, OpenAICompatLLM) and m.effort == "none"


def test_every_expected_fact_is_in_the_document_and_not_given_away_by_the_question():
    docs = {d["id"]: d["body"] for d in load_benchmark(1200)}
    assert len({q["question"] for q in ev.QUESTIONS}) == len(ev.QUESTIONS) == 60
    for q in ev.QUESTIONS:
        if q["doc"]:
            assert q["facts"] and all(re.search(p, docs[q["doc"]], re.I) for p in q["facts"]), q
            assert not ev.correct(q, q["question"]), q


def test_scoring_of_answers():
    known, unknown = {"doc": "d", "facts": [r"\b8192\b"]}, {"doc": None, "facts": []}
    assert ev.correct(known, "8192 bytes [1].") and not ev.correct(known, "1024 bytes [1].") and not ev.correct(known, REFUSAL)
    assert ev.correct(known, "If you do not specify a size, 8192 bytes are read [1].")
    assert not ev.correct(unknown, "If you do not specify a port, 5000 is used [2].")
    assert ev.correct(unknown, REFUSAL) and ev.correct(unknown, "I do not know.") and not ev.correct(unknown, "Port 5000 [2].")
