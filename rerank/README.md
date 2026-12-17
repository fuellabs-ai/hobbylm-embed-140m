# Late-interaction (MaxSim) reranking, opt-in

`hobbylm_maxsim.py` rescores the top candidates from dense search with token-level MaxSim over the model's per-token
output vectors (ColBERT-style). It uses the same weights and prompts. `encode()`, `encode_query()`,
`encode_document()` and the dense embedding do not change.

**Use it for long-document and question-answering retrieval. Do not turn it on for every query:** it hurts argument
retrieval (see "Measured results"). `rerank_long_docs` applies it only when the dense top-1 document has at least 512
tokens and leaves every other query's ranking exactly as dense search returned it ("Long-document mode").

## Usage

```python
import sys
sys.path.insert(0, "rerank")
from hobbylm_maxsim import encode_tokens, quantize_int8, rerank

model.max_seq_length = 2048                          # long documents

# Index time: store int8 token vectors next to the dense index (cache these).
doc_tokens = [quantize_int8(t) for t in encode_tokens(model, documents, "document")]

# Query time: dense search first, then rerank its top 32.
q = model.encode_query([query])
dense = model.similarity(q, model.encode_document(documents))[0]
top = dense.argsort(descending=True)[:32].tolist()
ranked = rerank(model, query, [documents[i] for i in top], doc_tokens=[doc_tokens[i] for i in top])
best = [top[i] for i, _ in ranked]
```

`rerank(..., dense_scores=dense[top], maxsim_weight=0.5)` blends z-scored dense and MaxSim scores (`fuse_scores`).
Demo: `python rerank/hobbylm_maxsim.py`.

### Long-document mode

```python
from hobbylm_maxsim import quantize_int4_hadamard, rerank_long_docs

doc_tokens = [quantize_int4_hadamard(t) for t in encode_tokens(model, documents, "document")]   # or quantize_int8

order, fired = rerank_long_docs(model, query, [documents[i] for i in top], doc_tokens=[doc_tokens[i] for i in top])
best = [top[i] for i in order]      # fired is False -> order is 0, 1, 2, ...: the dense ranking, untouched
```

The gate counts the dense top-1 document's tokens untruncated, with the document prompt and special tokens
(`count_tokens`); pass `top1_tokens=` if you store lengths. Below 512 nothing is encoded and the dense ranking is
returned as is. Above it the top 32 are reordered by pure MaxSim (ties keep the dense order); ranks below 32 do not move.

Two token stores:

| Store | Bytes per token (H = 512) | vs float32 |
|---|---:|---:|
| float32 | 2,048 | 1x |
| int8 (`quantize_int8`) | 514 | 3.98x smaller |
| Hadamard int4 (`quantize_int4_hadamard`) | 258 | 7.94x smaller |

Hadamard int4 rotates each token by a fixed seeded sign-flipped Hadamard matrix (`hadamard_rotation`, seed 0), then
rounds to 4 bits per dimension with a float16 scale per token. It needs no calibration data. Scoring decodes back to the
original space and leaves the query in float32.

## Measured results

Dense top-32 candidates, then MaxSim, same weights (mteb 2.27.18, nDCG@10). R10 is ten MTEB(eng, v2) retrieval tasks
at 512 tokens; LongEmbed is the four tasks in the main README at 2,048 tokens.

| | Dense | MaxSim, int8 store | Δ | Tasks up / down |
|---|---:|---:|---:|---:|
| LongEmbed (4 tasks, 2,048) | 49.33 | 56.29 | **+6.96** | 4 / 0 |
| R10 (10 tasks, 512) | 50.24 | 51.61 | +1.37 | 8 / 2 |
| R10 with `maxsim_weight=0.5` | 50.24 | 51.99 | +1.74 | 8 / 2 |

LongEmbed per task: NarrativeQA +4.82, QMSum +6.83, WikimQA +10.33, SummScreenFD +5.87.

Where it hurts:

- **ArguAna** (find the counter-argument): −7.16 with MaxSim alone, −2.61 with `maxsim_weight=0.5`. Token overlap
  rewards the same-side argument.
- **ClimateFEVER (hard negatives)**: −2.86 alone, −0.26 with `maxsim_weight=0.5`.

The int8 store matched float32 within noise (LongEmbed +6.96 vs +6.94, R10 +1.37 vs +1.37).

### Long-document mode on the full MTEB(eng, v2)

All 41 tasks of MTEB(eng, v2), official scores (mteb 2.27.18, model revision 21736fa, 512 tokens for queries and
dense search, 2,048 for the reranked documents). Pure MaxSim over the dense top 32, only for queries whose dense top-1
document has at least 512 tokens:

| | Dense | int8 store | Hadamard int4 store |
|---|---:|---:|---:|
| Mean over 41 tasks | 62.3533 | 62.3869 | 62.3880 |
| Mean over task types | 57.6904 | 57.7101 | 57.7107 |
| Retrieval type | 50.2441 | 50.3820 | 50.3865 |
| Mean Δ over the 8 tasks where the gate fired | | +0.172 | **+0.178** |

The gate fired on 8 tasks. On the other 33, including TRECCOVID (0 of 50 queries fired), every score equals dense
exactly (Δ 0.0000): short-document tasks are not touched.

| Task where it fired | Queries fired | int8 Δ | int4 Δ [95% CI] |
|---|---:|---:|---:|
| Touche2020.v3 | 9 / 49 | +1.468 | +1.467 [−0.21, +3.39] |
| FiQA2018 | 49 / 648 | +0.359 | +0.341 [+0.06, +0.64] |
| FEVERHardNegatives | 170 / 1,000 | +0.261 | +0.231 [−0.16, +0.63] |
| CQADupstackUnix | 67 / 1,072 | +0.070 | +0.122 [−0.16, +0.43] |
| SCIDOCS | 24 / 1,000 | +0.056 | +0.067 [−0.01, +0.15] |
| CQADupstackGaming | 8 / 1,595 | −0.034 | −0.034 [−0.09, +0.01] |
| ArguAna | 41 / 1,406 | −0.130 | −0.134 [−0.25, −0.01] |
| ClimateFEVERHardNegatives | 246 / 1,000 | −0.671 | **−0.637 [−1.09, −0.18]** |

CIs are a paired bootstrap over the fired queries (10,000 resamples). Read this honestly:

- The +0.178 mean over the firing tasks is not distinguishable from zero (95% CI [−0.05, +0.43]).
- **ClimateFEVERHardNegatives gets worse** (−0.64, CI excludes zero; 246 of 1,000 queries pass the gate). A likely
  reason, not separately measured: token overlap favours passages that share the claim's words without supporting or
  refuting it, as on ArguAna. Our pre-registered check
  allowed at most −0.50 on any task, so this configuration **failed** that check. That is why it stays opt-in and is
  never on by default.
- The clear win is long documents. On the four LongEmbed tasks at 2,048 tokens (49.31 dense in this run), pure MaxSim
  over the top 32 reaches 56.28 with int8 (+6.97) and 56.19 with Hadamard int4 (+6.89, 95% CI [+5.75, +8.05]); int4
  minus int8 is −0.08 [−0.25, +0.08], within noise. float32 tokens give 56.27.

## Cost

- Storage: 514 bytes per token in int8 (512 values and a float16 scale) and 258 in Hadamard int4 (256 bytes of
  packed 4-bit codes and a float16 scale), vs 2,048 in float32. Against the 2,048-byte dense vector, int8 is about
  (tokens / 4) times more: 25-75x for 100-300-token passages, about 500x at 2,048 tokens; int4 halves that.
- Latency (top 32): about 16 ms per query on an A100 with cached int8 tokens; re-encoding the candidates per query
  instead costs 0.25–0.4 s at 512 tokens and 1.5–2 s at 2,048. `chunk_size` bounds memory and does not change scores.
