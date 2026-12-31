"""Labels of the stored answers, and the evaluation of LLM metrics against them."""
import importlib
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
ej = importlib.import_module("eval_judges")
em = importlib.import_module("eval_models")


def test_every_corrected_label_belongs_to_a_stored_answer_and_changes_the_verdict():
    answers = {(r["model"], s, x["question"]): x[s] for r in (json.loads(p.read_text()) for p in em.OUT.glob("answers-*.json")) for x in r["rows"] for s in ("alone", "rag")}
    questions = {q["question"]: q for q in em.QUESTIONS}
    assert len(em.LABELS) == 24
    for (model, source, question), fix in em.LABELS.items():
        answer, q = answers[model, source, question], questions[question]
        assert answer.startswith(fix["answer_starts"]) and fix["label"] in {"right", "wrong", "mixed", "refused"} and fix["why"]
        by_rule = "refused" if em.REFUSED.search(answer) else "right" if em.correct(q, answer) else "wrong"
        assert em.verdict(model, source, q, answer) == fix["label"] != by_rule
        assert em.verdict(model, source, q, "zzz") == "wrong"            # a new answer is not covered by an old label


def test_cases_leave_out_refusals_and_citation_marks():
    cases = ej.cases()
    assert {c["label"] for c in cases} == {"right", "wrong", "mixed"} and all(c["document"] for c in cases)
    assert not any("[1]" in c["answer"] or "cannot answer from" in c["answer"] for c in cases)


@pytest.mark.parametrize("right,wrong,expected", [([1, 1], [0, 0], 1.0), ([0], [1], 0.0), ([1, 0], [1, 0], 0.5), ([1, 1], [1, 0], 0.75)])
def test_auc(right, wrong, expected):
    assert ej.auc(np.array(right, float), np.array(wrong, float)) == expected


def row(label, score, question, source="alone"):
    return {"label": label, "score": score, "question": question, "source": source, "model": "m", "seconds": 2.0, "calls": 1}


def test_a_metric_that_breaks_the_format_has_not_approved_the_answer():
    rows = [row("right", 1.0, "a"), row("right", None, "b"), row("wrong", 0.0, "c"), row("wrong", 1.0, "d"), row("mixed", None, "e")]
    first, line = ej.table_row("x", "j", rows)
    assert first == pytest.approx(0.5) and "| 1 / 2 | 1 / 2 | 2 | 1.0 | 2 |" in line


async def test_plain_question_sends_the_schema_and_reads_the_verdict():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"reason": "no", "right": false}'}}]})

    judge = ej.Judge("", "m", httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://x"))
    assert await ej.make_scorer("plain-question", judge)({"document": "D", "question": "Q", "answer": "A"}) == 0.0
    assert seen[0]["response_format"]["json_schema"]["schema"]["required"] == ["reason", "right"] and "D" in seen[0]["messages"][0]["content"] and judge.calls == 1
