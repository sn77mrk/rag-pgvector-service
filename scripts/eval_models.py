"""Evaluate learned models. Needs Postgres with pgvector (RAG_DSN) and an OpenAI-compatible endpoint (default: Ollama on this machine).

    python scripts/eval_models.py retrieval --embedder embeddinggemma     fusion weight chosen on development queries, scored on the others
    python scripts/eval_models.py retrieval --embedder none               BM25 alone and BM25 + cross-encoder
    python scripts/eval_models.py answers --model qwen3.5:4b              60 questions, with and without retrieval
    python scripts/eval_models.py report                                  score stored answers again, write results/MODELS.md

Raw rankings and answers go to results/models/. `pip install fastembed` is needed for the cross-encoder."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragsvc.config import Settings  # noqa: E402
from ragsvc.embeddings import Embedder, HashingEmbedder, OpenAICompatEmbedder  # noqa: E402
from ragsvc.evaluation import N_QUERIES, build_index, score_ranking  # noqa: E402
from ragsvc.llm import OpenAICompatLLM  # noqa: E402
from ragsvc.rerank import CrossEncoderReranker  # noqa: E402
from ragsvc.service import RagService  # noqa: E402

OUT = ROOT / "results" / "models"
QUESTIONS = [json.loads(line) for line in (ROOT / "data" / "questions.jsonl").read_text().splitlines()]
# question prefix, passage prefix, as the model cards ask for
PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "qwen3-embedding": ("Instruct: Given a question, retrieve passages that answer it\nQuery: ", ""),
}
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
DEPTH = 40
CLOSED_BOOK = "Answer the question in one or two sentences. If you do not know the answer, reply exactly: I do not know."
REFUSED = re.compile(r"\b(cannot|can't|can not|could not|unable to) (be )?(answer|determin|find)|\bdo(n't| not) know|"
                     r"(context|passages?|documents?)\b.{0,40}\b(do(es)? not|doesn't|don't) (contain|mention|provide|specify|include|have)", re.I)


def fresh_database(name: str) -> str:
    """Every embedding size needs its own schema, so every model gets its own database."""
    dsn = Settings().dsn
    db = re.sub(r"[^a-z0-9]+", "_", f"rag_{name.lower()}")
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {db}")   # type: ignore[arg-type]
        c.execute(f"CREATE DATABASE {db}")           # type: ignore[arg-type]
    return re.sub(r"/[^/?]+(\?|$)", rf"/{db}\1", dsn)


async def embedder_for(name: str, url: str) -> Embedder:
    if name == "none":
        return HashingEmbedder(256)
    q, d = PREFIXES.get(name.split(":")[0], ("", ""))
    async with httpx.AsyncClient(base_url=url, timeout=600) as c:
        r = await c.post("/embeddings", json={"model": name, "input": ["x"]})
        r.raise_for_status()
        dim = len(r.json()["data"][0]["embedding"])
    return OpenAICompatEmbedder(url, name, None, dim, batch=16, query_prefix=q, document_prefix=d, timeout=600)


async def index(name: str, url: str) -> tuple[RagService, list[dict[str, str]], float]:
    svc, items, seconds, _ = await build_index(1200, await embedder_for(name, url), fresh_database(name))
    return svc, items, seconds


def save(kind: str, name: str, data: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    (OUT / f"{kind}-{slug}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


async def retrieval(name: str, url: str) -> None:
    svc, items, seconds = await index(name, url)
    source = {it["id"]: it["source"] for it in items}
    asked = [{"query": q["question"], "source": source[q["doc"]]} for q in QUESTIONS if q["doc"]]
    test, dev = items[:N_QUERIES], items[N_QUERIES : 2 * N_QUERIES]
    ce = CrossEncoderReranker()
    try:
        out: dict[str, Any] = {"embedder": name, "dim": svc.embedder.dim, "ingest_seconds": round(seconds, 1), "methods": {}}
        weight = 0.0
        if name != "none":
            vecs = [await svc.embedder.embed_query(q["query"]) for q in dev]
            tuning = {}
            for w in WEIGHTS:
                hits = [await svc.store.search_hybrid(q["query"], v, DEPTH, DEPTH, "bm25", w) for q, v in zip(dev, vecs, strict=True)]
                tuning[w] = round(score_ranking(hits, dev)["ndcg@10"], 4)
            weight = max(tuning, key=lambda w: (tuning[w], -w))
            out |= {"tuning": tuning, "weight": weight}
            print("development queries, NDCG@10 per weight:", tuning, flush=True)
        methods = [("BM25", "bm25", False), ("BM25 + cross-encoder", "bm25", True)] if name == "none" else [
            ("vectors", "vector", False), ("BM25 + vectors", "hybrid", False), ("BM25 + vectors + cross-encoder", "hybrid", True)]
        svc.cfg = svc.cfg.model_copy(update={"vector_weight": weight, "candidate_depth": DEPTH})
        svc.reranker = ce
        for label, mode, rerank in methods:
            row: dict[str, Any] = {}
            for part, queries in (("docstrings", test), ("questions", asked)):
                results, lat = [], []
                for q in queries:
                    t = time.perf_counter()
                    results.append(await svc.retrieve(q["query"], mode, DEPTH, rerank))   # type: ignore[arg-type]
                    lat.append((time.perf_counter() - t) * 1000)
                row[part] = {**score_ranking(results, queries), "p50_ms": round(float(np.percentile(lat, 50)), 1)}
            out["methods"][label] = row
            print(f"{label:32} NDCG@10 {row['docstrings']['ndcg@10']:.3f}   questions Recall@5 {row['questions']['recall@5']:.3f}   "
                  f"{row['docstrings']['p50_ms']} ms", flush=True)
        save("retrieval", name, out)
    finally:
        await svc.store.close()


async def answers(model: str, embedder: str, weight: float, rerank: bool, url: str, note: str) -> None:
    svc, items, _ = await index(embedder, url)
    source = {it["id"]: it["source"] for it in items}
    svc.llm = llm = OpenAICompatLLM(url, model, reasoning_effort="none", timeout=900)
    svc.cfg = svc.cfg.model_copy(update={"vector_weight": weight, "candidate_depth": DEPTH})
    if rerank:
        svc.reranker = CrossEncoderReranker()
    rows = []
    try:
        for q in QUESTIONS:
            t = time.perf_counter()
            alone = (await llm.chat([{"role": "system", "content": CLOSED_BOOK}, {"role": "user", "content": q["question"]}])).content
            t1 = time.perf_counter()
            hits = await svc.retrieve(q["question"], "hybrid", svc.cfg.top_k, True)
            a = await svc.answer(q["question"])
            gold = source.get(q["doc"] or "")
            rows.append({"question": q["question"], "alone": alone, "rag": a.answer, "grounded": a.grounded,
                         "gold_retrieved": gold in {h.source for h in hits} if gold else None,
                         "gold_cited": gold in {c.source for c in a.citations} if gold else None,
                         "seconds": [round(t1 - t, 1), round(time.perf_counter() - t1, 1)]})
            ok = [correct(q, rows[-1][k]) for k in ("alone", "rag")]
            print(f"alone {'ok  ' if ok[0] else 'FAIL'}  rag {'ok  ' if ok[1] else 'FAIL'}  {q['question'][:70]} -> {a.answer[:110]!r}", flush=True)
        save("answers", model, {"model": model, "embedder": embedder, "weight": weight, "cross_encoder": rerank, "note": note, "rows": rows})
    finally:
        await svc.store.close()


def correct(q: dict[str, Any], answer: str) -> bool:
    """Answerable: every fact is in the answer. Not answerable from the documents: the model has to say so."""
    refused = bool(REFUSED.search(answer))
    return refused if q["doc"] is None else not refused and all(re.search(p, answer, re.I) for p in q["facts"])


# Answers that the rule above gets wrong, found by an AI assistant that read every answer next to its document.
LABELS = {(r["model"], r["source"], r["question"]): r for r in map(json.loads, (ROOT / "data" / "answer_labels.jsonl").read_text().splitlines())}


def verdict(model: str, source: str, q: dict[str, Any], answer: str) -> str:
    """right, wrong, mixed or refused. A corrected label counts only for the answer it was written for."""
    fix = LABELS.get((model, source, q["question"]))
    if fix and answer.startswith(fix["answer_starts"]):
        return str(fix["label"])
    if REFUSED.search(answer):
        return "refused"
    return "right" if correct(q, answer) else "wrong"


def wilson(ok: int, n: int, z: float = 1.96) -> str:
    p, d = ok / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"**{ok} / {n}** ({mid - half:.0%}–{mid + half:.0%})"


def gain(a: list[float], b: list[float]) -> str:
    """Mean difference per query with a 95% bootstrap interval; both methods answered the same queries."""
    d = np.asarray(a) - np.asarray(b)
    means = d[np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
    return f"{d.mean():+.3f} ({np.quantile(means, 0.025):+.3f} to {np.quantile(means, 0.975):+.3f})"


def report() -> str:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("retrieval-*.json"))]
    base = next((r["methods"]["BM25"] for r in runs if r["embedder"] == "none"), None)
    L = ["# Learned models", ""]
    if runs and base:
        rows = [(r, m, v) for r in runs for m, v in r["methods"].items()]
        rows.sort(key=lambda x: x[2]["docstrings"]["ndcg@10"])
        L += ["## Retrieval", "", f"The same {N_QUERIES} docstring queries as in REPORT.md, and {sum(1 for q in QUESTIONS if q['doc'])} questions written for this project in other words than the documents.",
              "The fusion weight was chosen for each embedding model on 400 other queries.", "",
              "| Method | Embedding model | NDCG@10 (95% CI) | Gain over BM25, same queries | Questions: right document in the top 5 | Median ms |", "|---|---|---|---|---|---|"]
        for r, m, v in rows:
            d, q = v["docstrings"], v["questions"]
            emb = "" if r["embedder"] == "none" else f"{r['embedder']}" + (f", weight {r['weight']}" if m != "vectors" else "")
            L.append(f"| {m} | {emb} | {d['ndcg@10']:.3f} ({d['ndcg_ci'][0]:.3f}–{d['ndcg_ci'][1]:.3f}) | "
                     f"{'' if m == 'BM25' else gain(d['per_query'], base['docstrings']['per_query'])} | {q['recall@5']:.0%} | {d['p50_ms']:.0f} |")
        L += ["", "Times include the embedding of the query on the same machine.", ""]
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("answers-*.json"))]
    if runs:
        n_a = sum(1 for q in QUESTIONS if q["doc"])
        L += ["## Answers", "", f"{n_a} questions with a known answer in one document, and {len(QUESTIONS) - n_a} that the documents cannot answer (the right reply is to say so).",
              "\"No documents\" is the same model answering from memory. A refusal to a question with a known answer counts as wrong, and so does a partly right answer.",
              "Answers are scored by a rule (the expected facts have to appear). An AI assistant then read every answer next to its document, and the labels that the rule got wrong are corrected in data/answer_labels.jsonl, with the reason.", "",
              "| Model | | Right answer | Says it does not know, when it should | Cites the right document | Grounding check stops | Median s |", "|---|---|---|---|---|---|---|"]
        for r in runs:
            by = {x["question"]: x for x in r["rows"]}
            for i, (key, label) in enumerate((("alone", "no documents"), ("rag", "with retrieval"))):
                known = [verdict(r["model"], key, q, by[q["question"]][key]) == "right" for q in QUESTIONS if q["doc"]]
                unknown = [correct(q, by[q["question"]][key]) for q in QUESTIONS if not q["doc"]]
                cited = sum(bool(x["gold_cited"]) for x in r["rows"])
                said = [(verdict(r["model"], "rag", q, by[q["question"]]["rag"]), by[q["question"]]["grounded"]) for q in QUESTIONS if q["doc"]]
                wrong, right = [g for v, g in said if v in ("wrong", "mixed")], [g for v, g in said if v == "right"]
                extra = (f"{sum(unknown)} / {len(unknown)} | {cited} / {n_a} | {wrong.count(False)} of {len(wrong)} wrong and {right.count(False)} of {len(right)} right answers"
                         if key == "rag" else " | | ")
                L.append(f"| {r['model'] if i == 0 else ''} | {label} | {wilson(sum(known), len(known))} | {extra} | "
                         f"{sorted(x['seconds'][i] for x in r['rows'])[len(r['rows']) // 2]:.0f} |")
        L += ["", *[f"* {r['model']}: {r['note']}; {r['embedder']}, weight {r['weight']}, cross-encoder {'on' if r['cross_encoder'] else 'off'}; "
                    f"the right document was among the 5 passages for {sum(bool(x['gold_retrieved']) for x in r['rows'])} of {n_a} questions." for r in runs], ""]
        for r in runs:
            L += [f"### Wrong with retrieval: {r['model']}", ""]
            by = {x["question"]: x for x in r["rows"]}
            for q in QUESTIONS:
                x = by[q["question"]]
                if not (correct(q, x["rag"]) if q["doc"] is None else verdict(r["model"], "rag", q, x["rag"]) == "right"):
                    why = "" if q["doc"] is None or x["gold_retrieved"] else " (document not retrieved)"
                    L.append(f"- *{q['question']}*{why} → {' '.join(x['rag'].split())[:200]}")
            L.append("")
    text = "\n".join(L).rstrip() + "\n"
    (ROOT / "results" / "MODELS.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["retrieval", "answers", "report"])
    ap.add_argument("--embedder", default="none")
    ap.add_argument("--weight", type=float, default=OpenAICompatEmbedder.fusion_weight)
    ap.add_argument("--cross-encoder", action="store_true")
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.what == "retrieval":
        asyncio.run(retrieval(a.embedder, a.base_url))
    elif a.what == "answers":
        asyncio.run(answers(a.model, a.embedder, a.weight, a.cross_encoder, a.base_url, a.note))
    print(report())


if __name__ == "__main__":
    main()
