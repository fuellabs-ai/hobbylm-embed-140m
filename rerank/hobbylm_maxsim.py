"""Optional CPU MaxSim reranking for HobbyLM-Embed dense candidates."""
import torch
import torch.nn.functional as F

INT8_MAX = 127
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


def maxsim(query, docs, chunk_size=16):
    """Sum each query token's best match. Accept CPU float tensors or int8 stores.

    Dequantize at most chunk_size documents at once. Use a separate matrix
    product per document so padding and batch size cannot affect ties.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    q = query.float()
    scores = torch.empty(len(docs), dtype=torch.float32)
    for start in range(0, len(docs), chunk_size):
        batch = [dequantize_int8(*d) if isinstance(d, tuple) else d.float()
                 for d in docs[start:start + chunk_size]]
        for i, doc in enumerate(batch, start):
            scores[i] = (q @ doc.T).amax(dim=1).sum()
    return scores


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
                     chunk_size=16):
    """Long-document mode: rerank the dense top-k with MaxSim only when the dense top-1 document is long.

    `documents` are the dense candidates in dense order (measured with the top 32). Returns (order, fired) as in
    `long_doc_order`. When the gate is closed nothing is encoded and the dense ranking is returned unchanged.
    doc_tokens: optional cached int8 tokens, in the same order as documents.
    top1_tokens: `count_tokens(model, documents[0])`, computed here when not given.
    """
    if not documents:
        return [], False
    if top1_tokens is None:
        top1_tokens = count_tokens(model, documents[0])
    if top1_tokens < min_tokens:
        return list(range(len(documents))), False
    if doc_tokens is None:
        doc_tokens = [quantize_int8(t) for t in encode_tokens(model, documents, "document")]
    elif len(doc_tokens) != len(documents):
        raise ValueError("expected one token store per document")
    q = encode_tokens(model, [query], "query")[0]
    return long_doc_order(q, doc_tokens, top1_tokens, min_tokens, chunk_size)
