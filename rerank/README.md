# Optional INT8 MaxSim for long files

Run dense retrieval first. Pass a small shortlist (e.g. 32 passages) in dense order. This CPU helper compares each query token to its closest document token and sums the similarities. It uses the loaded model's prompts and does not change the dense encoder.

```python
# From the repository root, with the example requirements installed
from examples._load import load
from rerank.hobbylm_maxsim import rerank_long_docs

model = load()
model.max_seq_length = 2048  # set before both retrieval and reranking
query = 'how do vaccines work'
candidates = ['Paris is the capital of France. ' * 100,
              'Vaccines train the immune system to recognise a pathogen.']
order, fired = rerank_long_docs(model, query, candidates)
print(fired, order)  # True, [1, 0]
```

If the first candidate is shorter than 512 tokens (including prompt and special tokens), the helper returns the input order without encoding. Otherwise it scores **all supplied candidates**. Ties preserve dense order. The length check uses untruncated text, but scoring sees only the model's context window. Split longer files into passages before retrieval.

For repeated queries, cache `[quantize_int8(t) for t in encode_tokens(model, candidates, 'document')]` and pass it as `doc_tokens` in matching order. Rebuild after changing weights, context length or prompts. Each retained 512-dimensional token costs 514 bytes (INT8 values and one FP16 scale), excluding container overhead. Scoring dequantizes to float32; this saves storage, not necessarily latency.

Keep this disabled by default. In the earlier [experiment](https://github.com/fuellabs-ai/hobbylm-embed-140m/pull/5), the gated INT8 mode lost 0.67 points on ClimateFEVERHardNegatives, exceeding the 0.50-point regression budget. Check retrieval quality on your own data. This smaller implementation has not been rebenchmarked on MTEB.

Run `python -m unittest tests.test_offline tests.test_rerank` from the repo root. Released-weight tests require the cached example model.
