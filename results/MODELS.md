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
