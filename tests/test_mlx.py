"""Offline tests for the MLX port's fast paths, on a tiny random model (no download, a few seconds).

Run with `python -m unittest discover tests`. Skipped when MLX (Apple Silicon) is not installed.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

try:
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "mlx"))

CONFIG = dict(vocab_size=64, hidden_size=64, num_hidden_layers=3, num_dense_layers=1, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, dense_intermediate_size=64, expert_intermediate_size=64,
              num_experts=8, num_experts_per_tok=2, rms_norm_eps=1e-6, rope_theta=10000.0, eot_token_id=1,
              pad_token_id=1)


def cos_min(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))).min())


@unittest.skipUnless(HAVE_MLX, "needs MLX (Apple Silicon)")
class FastPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hobbylm_mlx as hm
        cls.hm = hm
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        mx.random.seed(0)
        model = hm.HobbyLMModel(CONFIG)
        for _, mod in model.named_modules():       # expert weights are plain arrays: give them values
            if isinstance(mod, hm.Experts):
                mod.w13 = mx.random.normal(mod.w13.shape) * 0.05
                mod.w2 = mx.random.normal(mod.w2.shape) * 0.05
        model.update(model.parameters())
        mx.eval(model.parameters())
        mx.save_safetensors(os.path.join(d, "model.safetensors"), dict(tree_flatten(model.parameters())))
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(CONFIG, f)
        with open(os.path.join(d, "sentence_bert_config.json"), "w") as f:
            json.dump({"max_seq_length": 48}, f)
        vocab = {"<unk>": 0, "<eot>": 1, "query:": 2, "passage:": 3, **{f"w{i}": i + 4 for i in range(60)}}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.post_processor = processors.TemplateProcessing(single="$A <eot>", special_tokens=[("<eot>", 1)])
        tok.save(os.path.join(d, "tokenizer.json"))
        rng = np.random.default_rng(0)
        cls.texts = [" ".join(f"w{j}" for j in rng.integers(0, 60, n)) for n in
                     (3, 40, 7, 25, 1, 12, 33, 5, 18, 2, 44, 9, 27, 14, 6, 38, 21)]   # 17 texts, 1..44 words

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def encoder(self, **kw):
        return self.hm.Encoder(self.tmp.name, **kw)

    def test_rope_table_matches_per_call_expression_and_grows(self):
        hm = self.hm
        theta, hd = CONFIG["rope_theta"], CONFIG["head_dim"]
        inv = 1.0 / (theta ** (mx.arange(0, hd, 2).astype(mx.float32) / hd))
        for n in (5, hm.ROPE_MIN_POS):
            cos, sin = hm.rope_table(theta, hd, n)
            pos = mx.arange(n).astype(mx.float32)[:, None] * inv
            self.assertTrue(mx.array_equal(cos[:n], mx.cos(pos)).item())
            self.assertTrue(mx.array_equal(sin[:n], mx.sin(pos)).item())
        self.assertEqual(hm.rope_table(theta, hd, 10)[0].shape[0], hm.ROPE_MIN_POS)
        big = hm.ROPE_MIN_POS + 100                                  # grows on demand, same values for old positions
        cos2, _ = hm.rope_table(theta, hd, big)
        self.assertGreaterEqual(cos2.shape[0], big)
        self.assertTrue(mx.array_equal(cos2[: hm.ROPE_MIN_POS], mx.cos(mx.arange(hm.ROPE_MIN_POS).astype(mx.float32)[:, None] * inv)).item())

    def moe_pair(self, quantize, dtype=mx.float32):
        hm = self.hm
        mx.random.seed(1)
        moe = hm.MoE(CONFIG)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape)
        moe.expert_bias = mx.random.normal(moe.expert_bias.shape) * 0.1
        moe.experts.w13 = mx.random.normal(moe.experts.w13.shape) * 0.05
        moe.experts.w2 = mx.random.normal(moe.experts.w2.shape) * 0.05
        if quantize:
            moe.experts = hm.QuantizedExperts(moe.experts, group_size=32, bits=8)
        else:
            moe.experts.w13, moe.experts.w2 = moe.experts.w13.astype(dtype), moe.experts.w2.astype(dtype)
        mx.eval(moe.parameters())
        return moe

    def test_moe_sorted_matches_unsorted(self):
        k = CONFIG["num_experts_per_tok"]
        for quantize, dtype in ((False, mx.float16), (True, mx.float32), (True, mx.float16)):
            moe = self.moe_pair(quantize, dtype)
            for n in (3, self.hm.SORT_MIN_ROWS // k - 1, self.hm.SORT_MIN_ROWS // k, 50):
                x = mx.random.normal((n, CONFIG["hidden_size"])).astype(dtype)
                with mock.patch.object(self.hm, "SORT_MIN_ROWS", 10 ** 9):
                    want = moe(x)                                    # always the unsorted path
                got = moe(x)                                         # sorted iff n * k >= SORT_MIN_ROWS
                mx.eval(want, got)
                self.assertGreater(cos_min(np.array(got), np.array(want)), 0.99999, (quantize, dtype, n))
                self.assertLess(float(mx.abs(got - want).max()), 5e-3, (quantize, dtype, n))

    def test_float32_float_experts_skip_sorting(self):
        # sorted gather_mm is lossy in float32, so the float32 path must stay bit-identical to the unsorted one
        moe = self.moe_pair(False)
        x = mx.random.normal((50, CONFIG["hidden_size"]))
        with mock.patch.object(self.hm, "SORT_MIN_ROWS", 10 ** 9):
            want = moe(x)
        self.assertTrue(mx.array_equal(moe(x), want).item())

    def test_experts_mm_sorted_flag(self):
        moe = self.moe_pair(False)
        x = mx.random.normal((6, 1, CONFIG["hidden_size"]))
        idx = mx.array([0, 0, 2, 2, 5, 7])
        a = moe.experts.mm("w13", x, idx)
        b = moe.experts.mm("w13", x, idx, sorted_indices=True)
        self.assertLess(float(mx.abs(a - b).max()), 5e-3)

    def test_encode_preserves_input_order(self):
        sorted_enc, plain = self.encoder(), self.encoder(sort_by_length=False)
        a = sorted_enc.encode(self.texts, batch_size=4)
        b = plain.encode(self.texts, batch_size=4)
        self.assertEqual(a.shape, (len(self.texts), CONFIG["hidden_size"]))
        self.assertGreater(cos_min(a, b), 0.99999)
        for i in (0, 4, 10, 16):                                     # each row equals that text encoded on its own
            self.assertGreater(cos_min(a[i], plain.encode([self.texts[i]])[0]), 0.99999)

    def test_encode_empty_and_invalid_inputs(self):
        enc = self.encoder()
        out = enc.encode([])
        self.assertEqual(out.shape, (0, CONFIG["hidden_size"]))
        self.assertEqual(out.dtype, np.float32)
        out_ids = enc.encode_ids([])
        self.assertEqual(out_ids.shape, (0, CONFIG["hidden_size"]))
        self.assertEqual(out_ids.dtype, np.float32)
        with self.assertRaises(ValueError):
            enc.encode(["w1"], batch_size=0)
        with self.assertRaises(ValueError):
            enc.encode(["w1"], batch_size=-1)
        with self.assertRaises(ValueError):
            enc.encode_ids([[4, 1], []])
        with self.assertRaises(ValueError):
            enc.encode_ids([[4] * (enc.max_seq_length + 1)])

    def test_compile_matches_eager(self):
        for dtype in (mx.float32, mx.float16):
            a = self.encoder(dtype=dtype, compile=True).encode(self.texts, prompt_name="query")
            b = self.encoder(dtype=dtype, compile=False).encode(self.texts, prompt_name="query")
            self.assertGreater(cos_min(a, b), 0.9995, dtype)
        a = self.encoder(compile=True, s_bucket=0).encode(self.texts)
        b = self.encoder(compile=False, s_bucket=64).encode(self.texts)
        self.assertGreater(cos_min(a, b), 0.99999)

    def test_compile_quantized(self):
        kw = dict(bits=8, group_size=32)
        a = self.encoder(compile=True, **kw).encode(self.texts)
        b = self.encoder(compile=False, **kw).encode(self.texts)
        self.assertGreater(cos_min(a, b), 0.9995)

    def test_compiled_tail_batch_padding_preserves_values(self):
        # Non-power-of-two batch sizes (e.g. 3, 5, 11) pad to pow2 when compiled and slice back to [:n]
        for dtype, tol in ((mx.float32, 0.999999), (mx.float16, 0.9995)):
            comp = self.encoder(dtype=dtype, compile=True, sort_by_length=False)
            eager = self.encoder(dtype=dtype, compile=False, sort_by_length=False)
            for n in (3, 5, 11):
                got = comp.encode(self.texts[:n], batch_size=n)
                want = eager.encode(self.texts[:n], batch_size=n)
                self.assertEqual(got.shape, (n, CONFIG["hidden_size"]))
                self.assertTrue(np.isfinite(got).all())
                self.assertGreater(cos_min(got, want), tol, (dtype, n))

    def test_return_hidden_and_padding_invariance(self):
        enc = self.encoder(compile=False)
        ids = enc.tokenize([self.texts[1], self.texts[0]])
        n = len(ids[0])
        batch_ids = mx.array([ids[0], ids[1] + [1] * (n - len(ids[1]))])
        mask = mx.array([[1] * n, [1] * len(ids[1]) + [0] * (n - len(ids[1]))])
        emb, hidden = enc.model(batch_ids, mask, return_hidden=True)
        self.assertEqual(len(hidden), CONFIG["num_hidden_layers"] + 2)    # embed, every block, final norm
        self.assertTrue(mx.array_equal(emb, enc.model(batch_ids, mask)).item())
        mx.eval(emb)
        self.assertGreater(cos_min(np.array(emb[1]), enc.encode_ids([ids[1]])[0]), 0.99999)


if __name__ == "__main__":
    unittest.main()
