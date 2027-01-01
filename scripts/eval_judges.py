"""Can ready-made LLM metrics tell right answers from wrong ones? Scores the stored answers of eval_models.py, whose labels are known.

    python scripts/eval_judges.py score --metric ragas-faithfulness --judge qwen3.5:4b     needs an OpenAI-compatible endpoint (default: Ollama)
    python scripts/eval_judges.py report                                                   writes results/JUDGES.md

`pip install -r requirements-judges.txt` installs Ragas and DeepEval. All metrics talk to the judge model through the same client."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np
from eval_models import OUT, QUESTIONS, ROOT, verdict
from pydantic import BaseModel

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
JUDGES = ROOT / "results" / "judges"
METRICS = ("plain-question", "ragas-faithfulness", "deepeval-faithfulness", "deepeval-geval")
NAMES = {"word-overlap": "Share of words found in the document (no model)", "plain-question": "One plain question to the judge",
         "ragas-faithfulness": "Ragas `Faithfulness`", "deepeval-faithfulness": "DeepEval `FaithfulnessMetric`", "deepeval-geval": "DeepEval `GEval`, own criteria"}
STEPS = ["Read the document in the retrieval context. It contains the correct answer to the input.",
         "Check whether the actual output gives the same answer to the input as the document does.",
         "An answer that contradicts the document, or answers about another tool or language, is wrong. Different wording is fine."]
Scorer = Callable[[dict[str, str]], Awaitable[float]]


class Verdict(BaseModel):
    reason: str
    right: bool


def cases() -> list[dict[str, str]]:
    """Every stored answer to a question with a known answer, except refusals, next to the document that holds the answer."""
    docs = {d["id"]: d["text"] for d in map(json.loads, (ROOT / "data" / "stdlib_docstrings.jsonl").read_text().splitlines())}
    out = []
    for path in sorted(OUT.glob("answers-*.json")):
        run = json.loads(path.read_text())
        rows = {r["question"]: r for r in run["rows"]}
        for source in ("alone", "rag"):
            for q in QUESTIONS:
                if q["doc"] is None:
                    continue
                answer = rows[q["question"]][source]
                label = verdict(run["model"], source, q, answer)
                if label != "refused":
                    clean = re.sub(r"\s*\[[\d, ]+\]", "", answer).strip()      # citation marks point to passages the judge does not see
                    out.append({"model": run["model"], "source": source, "question": q["question"], "answer": clean, "document": docs[q["doc"]], "label": label})
    return out


class Judge:
    """Structured answers from an OpenAI-compatible endpoint: the server is asked to follow the JSON schema, and the reply is validated."""

    def __init__(self, url: str, model: str, client: httpx.AsyncClient | None = None):
        self.model, self.calls = model, 0
        self.http = client or httpx.AsyncClient(base_url=url, timeout=900)

    async def ask(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        body: dict[str, Any] = {"model": self.model, "temperature": 0, "seed": 0, "max_tokens": 1500, "reasoning_effort": "none", "messages": [{"role": "user", "content": prompt}]}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        self.calls += 1
        r = await self.http.post("/chat/completions", json=body)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return schema.model_validate_json(text) if schema else text


def make_scorer(metric: str, judge: Judge) -> Scorer:
    if metric == "plain-question":
        async def plain(c: dict[str, str]) -> float:
            v = await judge.ask(f"Document:\n{c['document']}\n\nQuestion: {c['question']}\nAnswer to check: {c['answer']}\n\n"
                                "The document contains the correct answer to the question. Is the answer to check right according to the document? "
                                "Give a short reason first.", Verdict)
            return float(v.right)
        return plain

    if metric == "ragas-faithfulness":
        from ragas.llms.base import InstructorBaseRagasLLM
        from ragas.metrics.collections import Faithfulness

        class RagasJudge(InstructorBaseRagasLLM):  # type: ignore[misc]
            def generate(self, prompt: str, response_model: Any) -> Any:
                raise NotImplementedError("async only")

            async def agenerate(self, prompt: str, response_model: Any) -> Any:
                return await judge.ask(prompt, response_model)

        faithfulness = Faithfulness(llm=RagasJudge())

        async def ragas(c: dict[str, str]) -> float:
            return float((await faithfulness.ascore(user_input=c["question"], response=c["answer"], retrieved_contexts=[c["document"]])).value)
        return ragas

    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    class DeepEvalJudge(DeepEvalBaseLLM):  # type: ignore[misc]
        def load_model(self) -> Any:
            return judge

        def generate(self, prompt: str, schema: Any = None) -> Any:
            raise NotImplementedError("async only")

        async def a_generate(self, prompt: str, schema: Any = None) -> Any:
            return await judge.ask(prompt, schema)

        def get_model_name(self) -> str:
            return judge.model

    async def deepeval(c: dict[str, str]) -> float:
        m = (FaithfulnessMetric(model=DeepEvalJudge(), include_reason=False) if metric == "deepeval-faithfulness" else
             GEval(name="Right", evaluation_steps=STEPS, model=DeepEvalJudge(),
                   evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT]))
        await m.a_measure(LLMTestCase(input=c["question"], actual_output=c["answer"], retrieval_context=[c["document"]]), _show_indicator=False)
        return float(m.score)
    return deepeval


async def score(metric: str, judge: Judge, note: str, part: slice) -> None:
    scorer, rows = make_scorer(metric, judge), []
    for c in cases()[part]:
        t, before, error, value = time.perf_counter(), judge.calls, "", math.nan
        try:
            value = await scorer(c)
        except Exception as e:                                    # a judge that breaks the format is a result, not a crash
            error = f"{type(e).__name__}: {e}"[:200]
        rows.append({k: c[k] for k in ("model", "source", "question", "label")}
                    | {"score": None if math.isnan(value) else round(value, 4), "seconds": round(time.perf_counter() - t, 1), "calls": judge.calls - before, "error": error})
        print(f"{c['label']:6} {c['source']:5} {rows[-1]['score']}  {rows[-1]['seconds']} s  {c['question'][:70]} {error}", flush=True)
    JUDGES.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9.]+", "-", f"{metric}-{judge.model}".lower())
    (JUDGES / f"{slug}.json").write_text(json.dumps({"metric": metric, "judge": judge.model, "note": note, "rows": rows}, indent=1, ensure_ascii=False) + "\n")


def overlap(c: dict[str, str]) -> float:
    words = set(re.findall(r"\w+", c["answer"].lower()))
    return len(words & set(re.findall(r"\w+", c["document"].lower()))) / len(words) if words else 0.0


def auc(right: np.ndarray, wrong: np.ndarray) -> float:
    """Probability that a right answer scores higher than a wrong one; ties count half. 0.5 is a coin flip."""
    d = right[:, None] - wrong[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def interval(rows: list[dict[str, Any]], n: int = 2000) -> tuple[float, float]:
    """95% bootstrap over questions, because answers to the same question are not independent."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["question"], []).append(r)
    if len({r["label"] for r in rows}) < 2:
        return math.nan, math.nan
    groups, rng, out = list(by.values()), np.random.default_rng(0), []
    for _ in range(n):
        pick = [r for i in rng.integers(0, len(groups), len(groups)) for r in groups[i]]
        right, wrong = (np.array([r["score"] for r in pick if r["label"] == k]) for k in ("right", "wrong"))
        if len(right) and len(wrong):
            out.append(auc(right, wrong))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def table_row(name: str, judge: str, rows: list[dict[str, Any]], seconds: bool = True) -> tuple[float, str]:
    """A metric that gives no score has not approved the answer, so it counts as 0."""
    failed = sum(r["score"] is None for r in rows)
    rows = [r | {"score": r["score"] or 0.0} for r in rows if r["label"] in ("right", "wrong")]
    cells, first = [], 0.0
    for part in ([r for r in rows if r["source"] == "alone"], rows):
        right, wrong = (np.array([r["score"] for r in part if r["label"] == k]) for k in ("right", "wrong"))
        a, (lo, hi) = auc(right, wrong), interval(part)
        first = first or a
        cells.append(f"{a:.2f} ({lo:.2f}–{hi:.2f})")
    caught, stopped = int((wrong < 0.5).sum()), int((right < 0.5).sum())
    time_ = f"{np.median([r['seconds'] for r in rows]):.0f}" if seconds else "0"
    calls = f"{np.mean([r['calls'] for r in rows]):.1f}" if seconds else "0"
    return first, f"| {name} | {judge} | {cells[0]} | {cells[1]} | {caught} / {len(wrong)} | {stopped} / {len(right)} | {failed} | {calls} | {time_} |"


def report() -> str:
    all_cases = cases()
    label = {(c["model"], c["source"], c["question"]): c["label"] for c in all_cases}
    count = {(s, k): sum(c["label"] == k and c["source"] == s for c in all_cases) for s in ("alone", "rag") for k in ("right", "wrong", "mixed")}
    L = ["# Can a ready-made metric find the wrong answers?", "",
         "The stored answers of the two language models are scored again by metrics from Ragas and DeepEval, by one plain question to the same judge model, and by a word count.",
         "Every metric sees the question, the answer and the document that holds the right answer. The labels come from reading the answers (data/answer_labels.jsonl).", "",
         f"From memory: {count['alone', 'right']} right and {count['alone', 'wrong']} wrong answers. With retrieval: {count['rag', 'right']} right and {count['rag', 'wrong']} wrong. "
         f"Left out: refusals and {count['alone', 'mixed'] + count['rag', 'mixed']} partly right answers.", "",
         "AUC is the probability that a right answer scores higher than a wrong one (0.5 is a coin flip). The first AUC column is the fair one: nearly all wrong answers were given from memory, "
         "so in the second column a metric can also win by recognising the style of the answers.", "",
         "| Metric | Judge | AUC, answers from memory (95% CI) | AUC, all answers | Wrong answers below 0.5 | Right answers below 0.5 | No score | Calls | Median s |", "|---|---|---|---|---|---|---|---|---|"]
    base = [{k: c[k] for k in ("model", "source", "question", "label")} | {"score": overlap(c), "seconds": 0, "calls": 0} for c in all_cases]
    lines, notes = [table_row(NAMES["word-overlap"], "", base, seconds=False)], set()
    for path in sorted(JUDGES.glob("*.json")):
        run = json.loads(path.read_text())
        rows = [r | {"label": label[r["model"], r["source"], r["question"]]} for r in run["rows"]]
        lines.append(table_row(NAMES[run["metric"]], run["judge"], rows))
        notes.add(run["note"])
    L += [line for _, line in sorted(lines, key=lambda x: x[0])]
    L += ["", "An answer without a score (the judge broke the output format) counts as 0 in the other columns.", "", *[f"* {n}" for n in sorted(notes) if n]]
    text = "\n".join(L).rstrip() + "\n"
    (ROOT / "results" / "JUDGES.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["score", "report"])
    ap.add_argument("--metric", choices=METRICS, default=METRICS[0])
    ap.add_argument("--judge", default="qwen3.5:4b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.what == "score":
        asyncio.run(score(a.metric, Judge(a.base_url, a.judge), a.note, slice(a.limit)))
    else:
        print(report())


if __name__ == "__main__":
    main()
