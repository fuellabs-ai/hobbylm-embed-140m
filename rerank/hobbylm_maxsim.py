"""Opt-in late-interaction (MaxSim) reranking for HobbyLM-Embed-140M, with an int8 or Hadamard int4 per-token store.

Rescores dense top-k candidates with ColBERT-style MaxSim over per-token output vectors; weights and `encode()` unchanged.
Opt-in for long-document and QA retrieval, not a default: it lowers argument retrieval (ArguAna). `rerank_long_docs`
only reranks when the dense top-1 document has at least 512 tokens and otherwise returns the dense order unchanged.
See README.md here.

    python rerank/hobbylm_maxsim.py
"""
import math
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.nn.functional as F

INT8_MAX = 127
INT4_MAX = 7
HADAMARD_SEED = 0
LONG_DOC_TOKENS = 512


def select_tokens(hidden, attention_mask, input_ids, eot_token_id=50256, normalize=True):
    """Per-text token vectors from a padded batch: (B, S, H) -> list of (n_i, H) float32, L2-normalised by default.

    Padding is dropped. The final EOT is dropped too: in `last_hidden_state` that slot holds the pooled mean, not a token.
    The kept tokens are exactly the ones the dense embedding averages.
    """
    out = []
    for h, m, ids in zip(hidden, attention_mask.bool(), input_ids):
        pos = m.nonzero(as_tuple=True)[0]
        if pos.numel() > 1 and int(ids[pos[-1]]) == eot_token_id:
            pos = pos[:-1]
        t = h[pos].float()
        out.append(F.normalize(t, p=2, dim=-1) if normalize else t)
    return out


def _features(model, texts):
    tokenize = getattr(model, "preprocess", None) or model.tokenize
    feats = tokenize(texts)
    return {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in feats.items()}


@torch.no_grad()
def encode_tokens(model, texts, prompt_name=None, batch_size=16, normalize=True):
    """Token vectors for `texts` from a loaded `SentenceTransformer` (same prompts as `encode_query` / `encode_document`).

    `prompt_name` is "query" or "document"; `model.max_seq_length` sets the truncation length (2,048 for long documents).
    """
    prompt = model.prompts.get(prompt_name, "") if prompt_name else ""
    eot = getattr(model[0].auto_model.config, "eot_token_id", 50256)
    out = []
    for i in range(0, len(texts), batch_size):
        feats = _features(model, [prompt + t for t in texts[i:i + batch_size]])
        res = model(dict(feats))
        toks = select_tokens(res["token_embeddings"], feats["attention_mask"], feats["input_ids"], eot, normalize)
        out += [t.cpu() for t in toks]
    return out


def quantize_int8(x):
    """Symmetric per-token int8: (n, H) float -> (int8 values (n, H), float16 scales (n,)). H + 2 bytes per token."""
    scale = x.abs().amax(dim=-1).clamp(min=1e-12) / INT8_MAX
    q = torch.round(x / scale[:, None]).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_int8(q, scale):
    return q.float() * scale.float()[:, None]


@lru_cache(maxsize=8)
def hadamard_rotation(dim, seed=HADAMARD_SEED):
    """R = diag(s) H / sqrt(dim): Sylvester Hadamard H with seeded random signs s. Orthogonal, so x @ R @ R.T == x.

    It spreads each token's mass evenly over the dimensions before 4-bit rounding. No training data; dim must be a power
    of two (512 for HobbyLM-Embed-140M).
    """
    if dim < 1 or dim & (dim - 1):
        raise ValueError(f"Hadamard rotation needs a power-of-two dimension, got {dim}")
    h = torch.ones(1, 1)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    signs = torch.randint(0, 2, (dim,), generator=torch.Generator().manual_seed(seed)) * 2 - 1
    return signs.float()[:, None] * h / math.sqrt(dim)


class Int4Tokens(NamedTuple):
    """Hadamard int4 tokens: two 4-bit codes per byte (even dimension in the low nibble), a float16 scale per token."""
    codes: torch.Tensor  # (n, H / 2) uint8
    scale: torch.Tensor  # (n,) float16
    seed: int = HADAMARD_SEED


def quantize_int4_hadamard(x, seed=HADAMARD_SEED):
    """Rotate by `hadamard_rotation`, then symmetric per-token 4-bit: (n, H) float -> Int4Tokens, H/2 + 2 bytes a token."""
    y = x.float() @ hadamard_rotation(x.shape[-1], seed).to(x.device)
    scale = (y.abs().amax(dim=-1) / INT4_MAX).half().clamp(min=torch.finfo(torch.float16).tiny)
    q = (torch.round(y / scale.float()[:, None]).clamp(-INT4_MAX, INT4_MAX) + INT4_MAX).to(torch.uint8)
    return Int4Tokens(q[:, 0::2] | (q[:, 1::2] << 4), scale, seed)


def dequantize_int4_hadamard(t):
    """Int4Tokens -> (n, H) float32 in the original (unrotated) space; queries stay float32 and are never rotated."""
    q = torch.stack([t.codes & 15, t.codes >> 4], dim=-1).flatten(-2).float() - INT4_MAX
    return (q * t.scale.float()[:, None]) @ hadamard_rotation(q.shape[-1], t.seed).to(q.device).T


CODECS = {"int8": quantize_int8, "int4": quantize_int4_hadamard}


def store_bytes(doc):
    """Bytes one stored document takes: a float tensor, a `quantize_int8` tuple or Int4Tokens."""
    parts = (doc.codes, doc.scale) if isinstance(doc, Int4Tokens) else doc if isinstance(doc, tuple) else (doc,)
    return sum(p.numel() * p.element_size() for p in parts)


def _as_float(doc):
    if isinstance(doc, Int4Tokens):
        return dequantize_int4_hadamard(doc)
    return dequantize_int8(*doc) if isinstance(doc, tuple) else doc.float()


def maxsim(query, docs, chunk_size=16):
    """MaxSim scores of one query against a list of documents.

    query: (m, H) token vectors. docs: list of (n_i, H) tensors, `quantize_int8` tuples or Int4Tokens.
    Returns (len(docs),) float32.
    Documents are scored `chunk_size` at a time, padded to the longest document overall, so peak memory is bounded by
    chunk_size x max_len x H and the result does not depend on chunk_size.
    """
    q = query.float()
    lengths = [int(d[0].shape[0] if isinstance(d, tuple) else d.shape[0]) for d in docs]
    width = max(lengths, default=0)
    scores = torch.empty(len(docs), dtype=torch.float32)
    for start in range(0, len(docs), chunk_size):
        part = docs[start:start + chunk_size]
        block = q.new_zeros(len(part), width, q.shape[-1])
        valid = torch.zeros(len(part), width, dtype=torch.bool)
        for j, d in enumerate(part):
            n = lengths[start + j]
            block[j, :n] = _as_float(d)
            valid[j, :n] = True
        sim = torch.einsum("mh,bnh->bmn", q, block).masked_fill(~valid[:, None, :], float("-inf"))
        scores[start:start + len(part)] = sim.amax(dim=-1).sum(dim=-1)
    return scores


def _zscore(x):
    x = x.float()
    return (x - x.mean()) / x.std(unbiased=False).clamp(min=1e-12)


def fuse_scores(dense, late, dense_weight=0.5, maxsim_weight=0.5):
    """Weighted sum of per-query z-scored dense and MaxSim scores over one candidate list."""
    return dense_weight * _zscore(torch.as_tensor(dense)) + maxsim_weight * _zscore(torch.as_tensor(late))


def _encode_store(model, documents, codec):
    if codec not in CODECS:
        raise ValueError(f"codec must be one of {sorted(CODECS)}, got {codec!r}")
    return [CODECS[codec](t) for t in encode_tokens(model, documents, "document")]


def rerank(model, query, documents, doc_tokens=None, dense_scores=None, maxsim_weight=1.0, chunk_size=16, codec="int8"):
    """Rerank `documents` (candidates from dense search) for `query`. Returns [(index, score)], best first.

    Ties keep the input order.

    doc_tokens: precomputed `encode_tokens(model, documents, "document")`, optionally passed through `quantize_int8` or
    `quantize_int4_hadamard` (cache these for a fixed corpus); otherwise they are encoded here with `codec`.
    With `dense_scores` and maxsim_weight < 1, the scores are fused with `fuse_scores`.
    """
    if doc_tokens is None:
        doc_tokens = _encode_store(model, documents, codec)
    q = encode_tokens(model, [query], "query")[0]
    scores = maxsim(q, doc_tokens, chunk_size=chunk_size)
    if dense_scores is not None and maxsim_weight < 1.0:
        scores = fuse_scores(dense_scores, scores, 1.0 - maxsim_weight, maxsim_weight)
    order = torch.sort(scores, descending=True, stable=True).indices
    return [(int(i), float(scores[i])) for i in order]


def count_tokens(model, text, prompt_name="document"):
    """Untruncated token count of a prompted text with special tokens: the length the long-document gate compares."""
    prompt = model.prompts.get(prompt_name, "") if prompt_name else ""
    return len(model.tokenizer(prompt + text, add_special_tokens=True, truncation=False)["input_ids"])


def long_doc_order(query_tokens, doc_tokens, top1_tokens, min_tokens=LONG_DOC_TOKENS, chunk_size=16):
    """The long-document rule on precomputed tokens. `doc_tokens` are the dense candidates in dense order.

    Returns (order, fired). If the dense top-1 document has fewer than `min_tokens` tokens, order is the dense order
    (0, 1, 2, ...) and fired is False. Otherwise order is by pure MaxSim, and ties keep the dense order.
    """
    if not doc_tokens or top1_tokens < min_tokens:
        return list(range(len(doc_tokens))), False
    scores = maxsim(query_tokens, doc_tokens, chunk_size=chunk_size)
    return torch.sort(scores, descending=True, stable=True).indices.tolist(), True


def rerank_long_docs(model, query, documents, doc_tokens=None, top1_tokens=None, min_tokens=LONG_DOC_TOKENS,
                     codec="int8", chunk_size=16):
    """Long-document mode: rerank the dense top-k with MaxSim only when the dense top-1 document is long.

    `documents` are the dense candidates in dense order (measured with the top 32). Returns (order, fired) as in
    `long_doc_order`. When the gate is closed nothing is encoded and the dense ranking is returned unchanged.
    doc_tokens: cached int8 or int4 tokens for `documents`; otherwise they are encoded here with `codec` ("int8"/"int4").
    top1_tokens: `count_tokens(model, documents[0])`, computed here when not given.
    """
    if not documents:
        return [], False
    if top1_tokens is None:
        top1_tokens = count_tokens(model, documents[0])
    if top1_tokens < min_tokens:
        return list(range(len(documents))), False
    if doc_tokens is None:
        doc_tokens = _encode_store(model, documents, codec)
    q = encode_tokens(model, [query], "query")[0]
    return long_doc_order(q, doc_tokens, top1_tokens, min_tokens, chunk_size)


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
    from _load import load

    model = load()
    model.max_seq_length = 2048  # long documents
    filler = " ".join(["The town board met on Tuesday to discuss the budget, road repairs and library hours."] * 32)
    docs = [
        "Paris is the capital and largest city of France. " + filler + " The Eiffel Tower was completed in 1889.",
        "The Montparnasse Tower is an office skyscraper in Paris, finished in 1973.",
        "Vaccines train the immune system to recognise a pathogen without causing the disease.",
    ]
    tokens = encode_tokens(model, docs, "document")  # cache the quantized tokens for a fixed corpus
    stores = {name: [quantize(t) for t in tokens] for name, quantize in CODECS.items()}
    n = sum(t.shape[0] for t in tokens)
    for name, store in stores.items():
        size = sum(store_bytes(d) for d in store)
        print(f"{name} token store: {size} bytes for {n} tokens ({size / n:.0f} B/token)")
    for query in ["what did the town board discuss on tuesday", "how do vaccines work"]:
        dense = model.similarity(model.encode_query([query]), model.encode_document(docs))[0]
        top = dense.argsort(descending=True).tolist()
        print(f"\n{query!r}  (dense top-1 has {count_tokens(model, docs[top[0]])} tokens)")
        for name, store in stores.items():
            order, fired = rerank_long_docs(model, query, [docs[i] for i in top], doc_tokens=[store[i] for i in top])
            print(f"  {name}: {'reranked' if fired else 'dense order kept'}")
            for i in order:
                print(f"    dense {float(dense[top[i]]):.4f}  {docs[top[i]][:60]}")
