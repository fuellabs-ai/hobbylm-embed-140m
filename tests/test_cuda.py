"""Offline tests for the CUDA grouped-MoE patch (`cuda/hobbylm_cuda.py`).

Run with `python -m unittest discover tests`. All core tests run on CPU without downloading weights;
the CUDA `torch._grouped_mm` + `torch.compile` test runs automatically when a CUDA GPU is present.
"""
import os
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "cuda"))
from hobbylm_hf import HobbyLMConfig, HobbyLMModel  # noqa: E402
import hobbylm_cuda as hc  # noqa: E402

EOT = 50256


def tiny_model(device="cpu"):
    torch.manual_seed(0)
    cfg = HobbyLMConfig(
        vocab_size=50304,
        hidden_size=64,
        num_hidden_layers=3,
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        dense_intermediate_size=96,
        expert_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
    )
    m = HobbyLMModel(cfg).eval().to(device)
    for mod in m.modules():
        if isinstance(getattr(mod, "w13", None), torch.nn.Parameter):
            torch.nn.init.normal_(mod.w13, std=0.02)
            torch.nn.init.normal_(mod.w2, std=0.02)
    return m


class _FakeSTWrapper(torch.nn.Module):
    """Minimal stand-in for SentenceTransformer's `_first_module().auto_model` nesting."""

    def __init__(self, inner):
        super().__init__()
        self._first = torch.nn.Module()
        self._first.auto_model = inner

    def _first_module(self):
        return self._first


class GroupedMoEPatch(unittest.TestCase):
    def test_cpu_patch_and_unpatch_parity(self):
        m = tiny_model("cpu")
        ids = torch.tensor([[11, 22, 33, 44, EOT], [55, 66, EOT, EOT, EOT]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        with torch.no_grad():
            ref = m(input_ids=ids, attention_mask=mask).pooler_output

        info = hc.patch_grouped_moe(m, compile=True, expert_dtype=torch.bfloat16)
        self.assertEqual(info["backend"], "sorted_loop")
        self.assertFalse(info["compiled"])
        self.assertEqual(info["n_layers"], 2)

        with torch.no_grad():
            got = m(input_ids=ids, attention_mask=mask).pooler_output
        cos = F.cosine_similarity(ref, got, dim=-1)
        self.assertGreater(float(cos.min()), 0.999)

        # Unpatch restores exact original output
        restored = hc.unpatch_grouped_moe(m)
        self.assertEqual(restored, 2)
        with torch.no_grad():
            after = m(input_ids=ids, attention_mask=mask).pooler_output
        self.assertTrue(torch.allclose(ref, after, atol=1e-6))

    def test_fp32_expert_dtype_matches_stock_exactly(self):
        m = tiny_model("cpu")
        ids = torch.tensor([[11, 22, 33, 44, EOT], [55, 66, 77, EOT, EOT]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
        with torch.no_grad():
            ref = m(input_ids=ids, attention_mask=mask).pooler_output
        hc.patch_grouped_moe(m, compile=False, expert_dtype=torch.float32)
        with torch.no_grad():
            got = m(input_ids=ids, attention_mask=mask).pooler_output
        self.assertTrue(torch.allclose(ref, got, atol=1e-6))

    def test_router_math_unchanged_under_autocast(self):
        m = tiny_model("cpu")
        moe = hc._moe_modules(m)[0]
        torch.manual_seed(7)
        moe.expert_bias.copy_(torch.randn_like(moe.expert_bias) * 0.1)
        x = torch.randn(19, 64)
        # Stock routing math (fp32)
        scores = torch.sigmoid(F.linear(x.float(), moe.gate.weight.float()))
        want_topi = torch.topk(scores + moe.expert_bias.float(), moe.top_k, dim=-1).indices
        want_topv = torch.gather(scores, -1, want_topi)
        # Patched helper must remain fp32 even inside bf16 autocast
        with torch.autocast("cpu", dtype=torch.bfloat16):
            flat_tok, vs, offs, counts = hc._sorted_rows(moe, x)
        self.assertEqual(vs.dtype, torch.float32)
        self.assertEqual(int(offs[-1].item()), x.shape[0] * moe.top_k)
        self.assertEqual(int(counts.sum().item()), x.shape[0] * moe.top_k)
        got_sum = torch.zeros(x.shape[0]).index_add_(0, flat_tok, vs)
        self.assertTrue(torch.allclose(got_sum, want_topv.sum(-1), atol=1e-6))

    def test_autograd_falls_back_to_stock_including_detached_inputs(self):
        m = tiny_model("cpu")
        hc.patch_grouped_moe(m, compile=False, expert_dtype=torch.bfloat16)
        moe = hc._moe_modules(m)[0]
        # Detached input (requires_grad=False) must still produce parameter gradients
        x = torch.randn(4, 5, 64)
        y = moe(x)
        y.sum().backward()
        self.assertIsNotNone(moe.gate.weight.grad)
        self.assertIsNotNone(moe.experts.w13.grad)
        self.assertIsNotNone(moe.experts.w2.grad)
        self.assertTrue(torch.isfinite(moe.experts.w13.grad).all())

    def test_weight_mutation_refreshes_cached_expert_buffers(self):
        m = tiny_model("cpu")
        hc.patch_grouped_moe(m, compile=False, expert_dtype=torch.bfloat16)
        moe = hc._moe_modules(m)[0]
        # Non-persistent buffers must not pollute state_dict()
        self.assertNotIn("_w13_fast", moe.experts.state_dict())
        self.assertNotIn("_w2_fast", moe.experts.state_dict())
        x = torch.randn(4, 5, 64)
        with torch.no_grad():
            before = moe(x)
            moe.experts.w13.zero_()
            after = moe(x)
        self.assertFalse(torch.equal(before, after))
        self.assertEqual(int(after.count_nonzero().item()), 0)

    def test_sentence_transformer_wrapper_unwrapping(self):
        m = tiny_model("cpu")
        wrapped = _FakeSTWrapper(m)
        info = hc.patch_grouped_moe(wrapped, compile=False)
        self.assertEqual(info["n_layers"], 2)
        self.assertEqual(hc.unpatch_grouped_moe(wrapped), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA GPU")
    def test_cuda_grouped_mm_and_compile_parity(self):
        m = tiny_model("cuda")
        ids = torch.tensor([[11, 22, 33, 44, EOT], [55, 66, 77, EOT, EOT]], device="cuda")
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], device="cuda")
        with torch.no_grad():
            ref = m(input_ids=ids, attention_mask=mask).pooler_output.float()

        info = hc.patch_grouped_moe(m, compile=True, expert_dtype=torch.bfloat16)
        if hasattr(torch, "_grouped_mm"):
            self.assertEqual(info["backend"], "grouped_mm")
        self.assertTrue(info["compiled"])
        with torch.no_grad(), hc.bf16_autocast(m):
            got = m(input_ids=ids, attention_mask=mask).pooler_output.float()
        cos = F.cosine_similarity(ref, got, dim=-1)
        self.assertGreater(float(cos.min()), 0.998)
        hc.unpatch_grouped_moe(m)


if __name__ == "__main__":
    unittest.main()
