# Can a ready-made metric find the wrong answers?

The stored answers of the two language models are scored again by metrics from Ragas and DeepEval, by one plain question to the same judge model, and by a word count.
Every metric sees the question, the answer and the document that holds the right answer. The labels come from reading the answers (data/answer_labels.jsonl).

From memory: 16 right and 48 wrong answers. With retrieval: 75 right and 1 wrong. Left out: refusals and 14 partly right answers.

AUC is the probability that a right answer scores higher than a wrong one (0.5 is a coin flip). The first AUC column is the fair one: nearly all wrong answers were given from memory, so in the second column a metric can also win by recognising the style of the answers.

| Metric | Judge | AUC, answers from memory (95% CI) | AUC, all answers | Wrong answers below 0.5 | Right answers below 0.5 | No score | Calls | Median s |
|---|---|---|---|---|---|---|---|---|
| Share of words found in the document (no model) |  | 0.60 (0.39–0.78) | 0.90 (0.84–0.94) | 47 / 49 | 26 / 91 | 0 | 0 | 0 |
| One plain question to the judge | gemma3:4b | 0.65 (0.58–0.71) | 0.65 (0.58–0.71) | 15 / 49 | 1 / 91 | 0 | 1.0 | 12 |
| DeepEval `FaithfulnessMetric` | gemma3:4b | 0.71 (0.55–0.84) | 0.71 (0.61–0.80) | 34 / 49 | 17 / 91 | 0 | 3.0 | 29 |
| Ragas `Faithfulness` | qwen3.5:4b | 0.77 (0.61–0.90) | 0.87 (0.81–0.93) | 42 / 49 | 23 / 91 | 0 | 2.0 | 71 |
| DeepEval `FaithfulnessMetric` | qwen3.5:4b | 0.79 (0.64–0.90) | 0.86 (0.79–0.93) | 28 / 49 | 6 / 91 | 0 | 3.0 | 71 |
| Ragas `Faithfulness` | gemma3:4b | 0.79 (0.67–0.90) | 0.85 (0.78–0.91) | 21 / 49 | 4 / 91 | 1 | 2.0 | 42 |
| DeepEval `GEval`, own criteria | gemma3:4b | 0.80 (0.66–0.91) | 0.84 (0.76–0.90) | 22 / 49 | 4 / 91 | 0 | 1.0 | 11 |
| DeepEval `GEval`, own criteria | qwen3.5:4b | 0.83 (0.75–0.91) | 0.84 (0.76–0.91) | 30 / 49 | 1 / 91 | 0 | 1.0 | 12 |
| One plain question to the judge | qwen3.5:4b | 0.89 (0.76–0.98) | 0.96 (0.92–0.99) | 47 / 49 | 4 / 91 | 0 | 1.0 | 10 |

An answer without a score (the judge broke the output format) counts as 0 in the other columns.

* Ragas 0.4.3, DeepEval 4.3.6, Ollama 0.40.26 on a GitHub runner without a GPU, thinking off, temperature 0, 2026-12-31
