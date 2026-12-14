# HobbyLM-Embed-140M on CUDA (Grouped MoE)

A drop-in CUDA fast path for [harims95/hobbylm-embed-140m](https://huggingface.co/harims95/hobbylm-embed-140m) in PyTorch / Sentence Transformers. It leaves [`hobbylm_hf/`](../hobbylm_hf/) untouched and patches the loaded model in place.

The reference `MoE.forward` loops over all 32 experts in Python with `.nonzero()` per expert. `patch_grouped_moe` replaces that loop with:

- **Unchanged fp32 routing math:** router linear, sigmoid, bias-assisted top-k selection, and weighted expert accumulation all run in float32 with `torch.autocast(..., enabled=False)`.
- **Grouped expert dispatch:** token-expert pairs are sorted by expert id on device (`argsort` + `scatter_add_` + `cumsum` `int32` offsets), collapsing the 32-expert loop into two `torch._grouped_mm` calls on CUDA when `expert_dtype=torch.bfloat16` (falling back to a sorted per-expert loop on CPU or PyTorch builds without `_grouped_mm`).
- **Cached non-persistent `bfloat16` expert buffers:** MoE expert weights (`w13`, `w2`) are cached as contiguous non-persistent buffers and refreshed automatically if device, dtype, or parameter version changes; embeddings, RMSNorm, RoPE, residual stream and the router stay in `float32`.
- **Optional `torch.compile` and autograd safety:** `compile=True` wraps the encoder forward with `torch.compile(..., dynamic=True)` on CUDA. Whenever autograd is enabled (`torch.is_grad_enabled()`), the patched forward delegates back to the original stock forward.

## Use

Requires PyTorch 2.9+ with CUDA for `torch._grouped_mm` (older versions and CPU fall back to the sorted loop automatically).

```python
import torch
from sentence_transformers import SentenceTransformer
from cuda.hobbylm_cuda import bf16_autocast, patch_grouped_moe

model = SentenceTransformer(
    "harims95/hobbylm-embed-140m",
    revision="ea708cee107818fa0c1871eebd26d82a1e3fb1aa",
    trust_remote_code=True,
    device="cuda",
)
patch_grouped_moe(model, compile=True)

queries = ["how do vaccines work?"]
passages = [
    "Vaccines train the immune system to recognise a pathogen without causing the disease.",
    "The Eiffel Tower was completed in 1889.",
]
with torch.inference_mode(), bf16_autocast(model):
    q = model.encode_query(queries)
    p = model.encode_document(passages)
print(model.similarity(q, p))
```

Call `unpatch_grouped_moe(model)` to restore the original `MoE.forward` and free the cached expert buffers.

## Tested

NVIDIA L4 (24 GB, SM 8.9), PyTorch 2.9.1+cu128, CUDA 12.8, pinned `harims95/hobbylm-embed-140m` revision `ea708cee`.

- **Unit and reference tests:** `python -m unittest discover -v tests` passes all 13 tests (all CPU + CUDA tests on L4; 12 passed + 1 CUDA-only skipped on CPU), including `test_files_match_released_hashes` and the Sentence Transformers reference-vector checks.
- **Cosine parity vs stock float32** (100 synthetic passages, observed 9–291 words, clipped `[4, 340]`, `prompt_name="passage"`, `batch_size=32`, under `bf16_autocast`):
  - `grouped_compiled`: min cosine `0.999386`, p05 `0.999662`, mean `0.999870`, max abs `0.005362`
  - `grouped_eager` (`compile=False`): min cosine `0.998945`, p05 `0.999612`, mean `0.999845`, max abs `0.005896`
- **Throughput on `SentenceTransformer.encode()`** (randomized paired blocks vs stock `float32`, synthetic variable-length passages, warmed up; brackets show observed min–max across blocks):
  - `bs=1` (48 docs, 12 blocks): `10.2` -> `39.5` docs/s (**3.90x**, `[3.79–3.99]`; eager `3.01x`)
  - `bs=8` (256 docs, 12 blocks): `72.3` -> `294.6` docs/s (**4.06x**, `[3.84–4.21]`; eager `3.18x`)
  - `bs=64` (1,024 docs, 12 blocks): `333.6` -> `1,065.6` docs/s (**3.17x**, `[2.89–3.43]`; eager `1.87x`)
  - `bs=192` (1,536 docs, 10 blocks): `377.6` -> `986.5` docs/s (**2.61x**, `[2.56–2.65]`; eager `1.41x`)

## Licence

Apache-2.0 ([LICENSE](../LICENSE)).
