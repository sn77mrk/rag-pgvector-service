# Learned models

## Retrieval

The same 400 docstring queries as in REPORT.md, and 48 questions written for this project in other words than the documents.
The fusion weight was chosen for each embedding model on 400 other queries.

| Method | Embedding model | NDCG@10 (95% CI) | Gain over BM25, same queries | Questions: right document in the top 5 | Median ms |
|---|---|---|---|---|---|
| BM25 |  | 0.513 (0.473–0.552) |  | 73% | 14 |
| vectors | nomic-embed-text | 0.522 (0.484–0.562) | +0.009 (-0.026 to +0.043) | 77% | 42 |
| vectors | all-minilm | 0.539 (0.501–0.576) | +0.026 (-0.013 to +0.065) | 79% | 11 |
| BM25 + cross-encoder |  | 0.541 (0.500–0.581) | +0.028 (+0.002 to +0.053) | 88% | 878 |
| BM25 + vectors + cross-encoder | nomic-embed-text, weight 1.0 | 0.555 (0.518–0.594) | +0.042 (+0.014 to +0.069) | 88% | 818 |
| BM25 + vectors | all-minilm, weight 4.0 | 0.556 (0.521–0.594) | +0.043 (+0.011 to +0.074) | 90% | 18 |
| BM25 + vectors | nomic-embed-text, weight 1.0 | 0.559 (0.521–0.598) | +0.046 (+0.023 to +0.068) | 85% | 52 |
| BM25 + vectors + cross-encoder | all-minilm, weight 4.0 | 0.559 (0.523–0.598) | +0.046 (+0.017 to +0.074) | 88% | 358 |
| BM25 + vectors + cross-encoder | embeddinggemma, weight 4.0 | 0.564 (0.527–0.602) | +0.051 (+0.022 to +0.079) | 83% | 773 |
| BM25 + vectors + cross-encoder | qwen3-embedding:0.6b, weight 4.0 | 0.595 (0.560–0.632) | +0.082 (+0.053 to +0.109) | 83% | 820 |
| BM25 + vectors | qwen3-embedding:0.6b, weight 4.0 | 0.650 (0.614–0.683) | +0.137 (+0.107 to +0.167) | 83% | 221 |
| vectors | qwen3-embedding:0.6b | 0.651 (0.616–0.687) | +0.138 (+0.100 to +0.180) | 73% | 210 |
| BM25 + vectors | embeddinggemma, weight 4.0 | 0.671 (0.637–0.709) | +0.158 (+0.128 to +0.188) | 88% | 47 |
| vectors | embeddinggemma | 0.709 (0.675–0.744) | +0.196 (+0.160 to +0.234) | 90% | 36 |

Times include the embedding of the query on the same machine.

## Answers

48 questions with a known answer in one document, and 12 that the documents cannot answer (the right reply is to say so).
"No documents" is the same model answering from memory. A refusal to a question with a known answer counts as wrong, and so does a partly right answer.
Answers are scored by a rule (the expected facts have to appear). An AI assistant then read every answer next to its document, and the labels that the rule got wrong are corrected in data/answer_labels.jsonl, with the reason.

| Model | | Right answer | Says it does not know, when it should | Cites the right document | Grounding check stops | Median s |
|---|---|---|---|---|---|---|
| ministral-3:3b | no documents | **6 / 48** (6%–25%) |  | |  | 3 |
|  | with retrieval | **33 / 48** (55%–80%) | 12 / 12 | 28 / 48 | 1 of 3 wrong and 3 of 33 right answers | 9 |
| qwen3.5:4b | no documents | **10 / 48** (12%–34%) |  | |  | 7 |
|  | with retrieval | **42 / 48** (75%–94%) | 12 / 12 | 32 / 48 | 0 of 1 wrong and 5 of 42 right answers | 17 |

* ministral-3:3b: Ollama 0.40.26 on a GitHub runner without a GPU, thinking off, 2026-12-29; embeddinggemma, weight 4.0, cross-encoder off; the right document was among the 5 passages for 42 of 48 questions.
* qwen3.5:4b: Ollama 0.40.26 on a GitHub runner without a GPU, thinking off, 2026-12-29; embeddinggemma, weight 4.0, cross-encoder off; the right document was among the 5 passages for 42 of 48 questions.

### Wrong with retrieval: ministral-3:3b

- *I want repeatable random draws from an estimated density. Which argument gives me that?* (document not retrieved) → I cannot answer from the provided context.
- *What do I get when Python cannot find out the real name of the CPU?* (document not retrieved) → I cannot answer from the provided context.
- *What happens if I wake up all waiters of an asyncio condition without holding its lock?* (document not retrieved) → I cannot answer from the provided context.
- *When I add a prefix to every line of a text, which lines are skipped by default?* → I cannot answer from the provided context.
- *What can happen if I safely evaluate a very complex literal expression from a string?* → I cannot answer from the provided context.
- *In which mode is a nameless temporary file opened unless I say otherwise?* → The nameless temporary file is opened in binary mode by default, unless explicitly specified otherwise as text mode [3].
- *What range of compression levels does one-shot gzip compression accept?* → I cannot answer from the provided context.
- *What do I get if I mark more queue tasks as finished than were ever put in?* → I cannot answer from the provided context.
- *Does a type cast from the typing module check the value when the program runs?* → I cannot answer from the provided context.
- *How do I make zip complain when the iterables have different lengths?* → I cannot answer from the provided context.
- *How can I start an embedded interactive console without the goodbye message?* → I cannot answer from the provided context.
- *How many bytes are read at once by default during a binary FTP download?* (document not retrieved) → I cannot answer from the provided context.
- *After a queue is shut down, how do I make pending gets fail at once instead of waiting until it is empty?* → Set `'immediate'` to **True** when calling `get()` to make pending gets fail immediately upon shutdown [2].
- *Which MIME main type do I get by default when I iterate over the parts of an e-mail by type?* → text/plain [2].
- *Which error do I get for the geometric mean of a list that contains a negative number?* → I cannot answer from the provided context.

### Wrong with retrieval: qwen3.5:4b

- *I want repeatable random draws from an estimated density. Which argument gives me that?* (document not retrieved) → The `counts` parameter allows repeated elements to be specified one at a time, enabling repeatable random draws [2].
- *What do I get when Python cannot find out the real name of the CPU?* (document not retrieved) → I cannot answer from the provided context.
- *Which MIME type does the simple HTTP server fall back to for an unknown file extension?* → I cannot answer from the provided context.
- *How many bytes are read at once by default during a binary FTP download?* (document not retrieved) → The provided context does not specify the default number of bytes read at once during a binary FTP download. I cannot answer from the provided context.
- *After a queue is shut down, how do I make pending gets fail at once instead of waiting until it is empty?* → The provided context does not explain how to make pending `gets` fail immediately after a queue is shut down; it only states that `gets` will raise `QueueShutDown` if the queue has been shut down and 
- *What happens to an asyncio transport when the end-of-file callback of its protocol returns nothing?* → The provided context does not contain information about what happens when the end-of-file callback returns nothing. I cannot answer from the provided context.
