# SPDX-License-Identifier: Apache-2.0
"""Fast CUDA inference patch for HobbyLM-Embed-140M (`hobbylm_hf/modeling_hobbylm.py`).

The reference `MoE.forward` iterates over all 32 experts in Python with `.nonzero()` per expert.
This module patches the MoE layers of an already-loaded `HobbyLMModel` or `SentenceTransformer` in
place without modifying `hobbylm_hf/`:

  1. Routing math is untouched and guarded with `torch.autocast(..., enabled=False)`: fp32 sigmoid
     router, selection via `scores + expert_bias`, unbiased top-k weights without renormalisation,
     and fp32 accumulation of expert outputs.
  2. Token-expert pairs are sorted on device (`argsort` + `scatter_add_` + `cumsum` int32 offsets).
  3. MoE expert weights (`w13`, `w2`) are cached as contiguous non-persistent `bfloat16` buffers and
     automatically refreshed if the underlying parameter version or device changes; embeddings,
     RMSNorm, RoPE, residual stream and the router stay in fp32.
  4. On CUDA with PyTorch `torch._grouped_mm`, the 32 per-expert GEMMs collapse into two grouped
     GEMMs (`w13`, then SwiGLU, then `w2`). On CPU or older PyTorch without `_grouped_mm`, it falls
     back to a sorted per-expert loop using the same routing math.
  5. Optional `torch.compile(..., dynamic=True)` on CUDA wraps the encoder forward pass.

Whenever autograd is enabled (`torch.is_grad_enabled()`), the patched forward delegates back to the
original stock forward so training and detached-input parameter gradients remain exact.
"""
from __future__ import annotations

import types
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying HobbyLMModel whether given a SentenceTransformer or a raw HF model."""
    if hasattr(model, "_first_module"):
        first = model._first_module()
        if hasattr(first, "auto_model"):
            return first.auto_model
    if hasattr(model, "auto_model"):
        return model.auto_model
    return model


def _is_hobbylm_moe(m: nn.Module) -> bool:
    return (
        hasattr(m, "experts")
        and hasattr(m, "expert_bias")
        and hasattr(m, "gate")
        and hasattr(m, "top_k")
        and hasattr(m, "n_experts")
        and hasattr(m.experts, "w13")
        and hasattr(m.experts, "w2")
    )


def _moe_modules(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if _is_hobbylm_moe(m)]


def _sorted_rows(moe: nn.Module, x2d: torch.Tensor):
    """Exact fp32 sigmoid router (autocast explicitly disabled) + expert-sorted index/offset table."""
    with torch.autocast(device_type=x2d.device.type, enabled=False):
        scores = torch.sigmoid(F.linear(x2d.float(), moe.gate.weight.float()))
        topi = torch.topk(scores + moe.expert_bias.float(), moe.top_k, dim=-1).indices
        topv = torch.gather(scores, -1, topi)
    flat_e = topi.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    flat_tok = torch.div(order, moe.top_k, rounding_mode="floor")
    counts = torch.zeros(moe.n_experts, device=flat_e.device, dtype=torch.int32)
    counts.scatter_add_(0, flat_e, torch.ones_like(flat_e, dtype=torch.int32))
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    return flat_tok, topv.reshape(-1)[order], offs, counts


def _get_expert_buffers(experts: nn.Module, target_device: torch.device, expert_dtype: torch.dtype):
    """Return contiguous cached (w13, w2), refreshing if device, dtype, or parameter version changed."""
    if torch.compiler.is_compiling():
        w13 = getattr(experts, "_w13_fast", None)
        w2 = getattr(experts, "_w2_fast", None)
        if w13 is not None and w2 is not None and w13.device == target_device and w13.dtype == expert_dtype:
            return w13, w2
        return (
            experts.w13.detach().to(device=target_device, dtype=expert_dtype).contiguous(),
            experts.w2.detach().to(device=target_device, dtype=expert_dtype).contiguous(),
        )
    v13, v2 = experts.w13._version, experts.w2._version
    key = (target_device, expert_dtype, v13, v2)
    w13 = getattr(experts, "_w13_fast", None)
    w2 = getattr(experts, "_w2_fast", None)
    if w13 is None or w2 is None or getattr(experts, "_fast_cache_key", None) != key or w13.device != target_device:
        w13 = experts.w13.detach().to(device=target_device, dtype=expert_dtype).contiguous()
        w2 = experts.w2.detach().to(device=target_device, dtype=expert_dtype).contiguous()
        experts.register_buffer("_w13_fast", w13, persistent=False)
        experts.register_buffer("_w2_fast", w2, persistent=False)
        experts._fast_cache_key = key
    return w13, w2


def _make_grouped_forward(expert_dtype: torch.dtype):
    def forward_grouped(moe: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            return moe._stock_forward(x)
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])
        flat_tok, vs, offs, counts = _sorted_rows(moe, x2d)
        xs = x2d[flat_tok].to(expert_dtype)
        w13, w2 = _get_expert_buffers(moe.experts, xs.device, expert_dtype)
        use_gmm = xs.is_cuda and hasattr(torch, "_grouped_mm") and expert_dtype == torch.bfloat16
        if use_gmm:
            h = torch._grouped_mm(xs, w13, offs=offs)
            gate, up = h.chunk(2, dim=-1)
            mid = (F.silu(gate) * up).contiguous()
            y = torch._grouped_mm(mid, w2, offs=offs)
        else:
            y = xs.new_empty((xs.shape[0], shape[-1]))
            start = 0
            for e, c in enumerate(counts.tolist()):
                if c == 0:
                    continue
                h = xs[start : start + c] @ w13[e]
                gate, up = h.chunk(2, dim=-1)
                y[start : start + c] = (F.silu(gate) * up) @ w2[e]
                start += c
        with torch.autocast(device_type=x2d.device.type, enabled=False):
            out = torch.zeros_like(x2d, dtype=torch.float32)
            out.index_add_(0, flat_tok, y.float() * vs.float().unsqueeze(-1))
        return out.to(x.dtype).reshape(shape)

    return forward_grouped


def patch_grouped_moe(
    model: nn.Module,
    *,
    compile: bool = True,
    expert_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Patch every HobbyLM MoE layer in `model` in place (reversible via `unpatch_grouped_moe`).

    Works on both `HobbyLMModel` and `SentenceTransformer` wrappers. Returns a dict describing
    the active backend (`grouped_mm` vs `sorted_loop`, whether `torch.compile` was applied, and
    the number of patched layers).
    """
    inner = _unwrap_model(model)
    unpatch_grouped_moe(model)
    moes = _moe_modules(inner)
    if not moes:
        raise ValueError("No HobbyLM MoE layers found in model")

    on_cuda = moes[0].gate.weight.is_cuda
    use_gmm = bool(on_cuda and hasattr(torch, "_grouped_mm") and expert_dtype == torch.bfloat16)
    fwd = _make_grouped_forward(expert_dtype=expert_dtype)

    for moe in moes:
        moe._stock_forward = moe.forward
        _get_expert_buffers(moe.experts, moe.experts.w13.device, expert_dtype)
        moe.forward = types.MethodType(fwd, moe)

    compiled = False
    compile_error = None
    if compile and on_cuda:
        try:
            inner._stock_model_forward = inner.forward
            inner.forward = torch.compile(inner.forward, dynamic=True)
            compiled = True
        except Exception as exc:  # pragma: no cover - depends on local CUDA/Inductor toolchain
            compile_error = f"{type(exc).__name__}: {exc}"

    backend = "grouped_mm" if use_gmm else "sorted_loop"
    return {
        "backend": backend,
        "compiled": compiled,
        "compile_error": compile_error,
        "expert_dtype": str(expert_dtype),
        "n_layers": len(moes),
        "device": str(moes[0].gate.weight.device),
    }


def unpatch_grouped_moe(model: nn.Module) -> int:
    """Restore original MoE and model forwards and free cached expert buffers."""
    inner = _unwrap_model(model)
    if hasattr(inner, "_stock_model_forward"):
        inner.forward = inner._stock_model_forward
        del inner._stock_model_forward
    n = 0
    for moe in _moe_modules(inner):
        if hasattr(moe, "_stock_forward"):
            moe.forward = moe._stock_forward
            del moe._stock_forward
            n += 1
        for attr in ("_w13_fast", "_w2_fast", "_fast_cache_key"):
            if attr in moe.experts._buffers:
                del moe.experts._buffers[attr]
            elif hasattr(moe.experts, attr):
                delattr(moe.experts, attr)
    return n


def bf16_autocast(model: nn.Module):
    """Convenience context manager: bf16 autocast on CUDA, no-op on CPU."""
    inner = _unwrap_model(model)
    dev = next(inner.parameters()).device
    if dev.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()
