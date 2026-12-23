"""Tests for rerank/hobbylm_maxsim.py: offline; released weights optional."""
import os
import sys
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "rerank"))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import hobbylm_maxsim as hm  # noqa: E402
from hobbylm_hf import HobbyLMConfig, HobbyLMModel  # noqa: E402

EOT = 50256


def tiny():
    torch.manual_seed(0)
    cfg = HobbyLMConfig(vocab_size=50304, hidden_size=64, num_hidden_layers=3, num_dense_layers=1, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, dense_intermediate_size=96, expert_intermediate_size=16,
                        num_experts=8, num_experts_per_tok=2)
    m = HobbyLMModel(cfg).eval()
    for mod in m.modules():
        if isinstance(getattr(mod, "w13", None), torch.nn.Parameter):
            torch.nn.init.normal_(mod.w13, std=0.02)
            torch.nn.init.normal_(mod.w2, std=0.02)
    return m


def unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(*shape, generator=g), dim=-1)


def corpus(n_docs=24, dim=64, seed=0):
    """A query and documents of varying length; document 0 holds noisy copies of the query tokens."""
    g = torch.Generator().manual_seed(seed)
    q = unit(6, dim, seed=seed)
    docs = [unit(int(torch.randint(5, 60, (1,), generator=g)), dim, seed=seed + 1 + i) for i in range(n_docs)]
    docs[0] = F.normalize(torch.cat([q + 0.3 * torch.randn(q.shape, generator=g), docs[0]]), dim=-1)
    return q, docs


def reference(q, docs):
    return torch.stack([(q @ d.T).max(dim=1).values.sum() for d in docs])


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


class TokenSelection(unittest.TestCase):
    def test_padding_and_pooled_slot_are_dropped(self):
        m = tiny()
        ids = torch.tensor([[11, 22, 33, 44, EOT], [55, 66, EOT, EOT, EOT]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        with torch.no_grad():
            out = m(input_ids=ids, attention_mask=mask)
            toks = hm.select_tokens(out.last_hidden_state, mask, ids, EOT)
            self.assertEqual([t.shape[0] for t in toks], [4, 2])
            for r, n in ((0, 5), (1, 3)):
                alone = m(input_ids=ids[r:r + 1, :n]).last_hidden_state[0, : n - 1]
                self.assertGreater(float(F.cosine_similarity(toks[r], alone, dim=-1).min()), 0.99999)
                torch.testing.assert_close(toks[r].norm(dim=-1), torch.ones(n - 1))

    def test_padded_positions_never_reach_the_score(self):
        m = tiny()
        ids = torch.tensor([[11, 22, 33, EOT, EOT, EOT]])
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        with torch.no_grad():
            h = m(input_ids=ids, attention_mask=mask).last_hidden_state
        poisoned = h.clone()
        poisoned[:, 3:] = 1e6                     # the pooled EOT slot and the padding
        q = unit(4, 64)
        clean = hm.maxsim(q, hm.select_tokens(h, mask, ids, EOT))
        dirty = hm.maxsim(q, hm.select_tokens(poisoned, mask, ids, EOT))
        self.assertEqual(float((clean - dirty).abs().max()), 0.0)

    def test_dense_embedding_unchanged(self):
        m = tiny()
        ids = torch.tensor([[11, 22, 33, 44, EOT], [55, 66, EOT, EOT, EOT]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        with torch.no_grad():
            before = m(input_ids=ids, attention_mask=mask).pooler_output
            hm.select_tokens(m(input_ids=ids, attention_mask=mask).last_hidden_state, mask, ids, EOT)
            after = m(input_ids=ids, attention_mask=mask).pooler_output
        self.assertTrue(torch.equal(before, after))


class MaxSim(unittest.TestCase):
    def test_matches_per_document_reference(self):
        q, docs = corpus()
        torch.testing.assert_close(hm.maxsim(q, docs), reference(q, docs), rtol=1e-5, atol=1e-5)

    def test_chunking_is_bit_exact(self):
        q, docs = corpus()
        full = hm.maxsim(q, docs, chunk_size=len(docs))
        for c in (1, 3, 7):
            self.assertEqual(float((hm.maxsim(q, docs, chunk_size=c) - full).abs().max()), 0.0, c)

    def test_relevant_document_ranks_first(self):
        q, docs = corpus()
        self.assertEqual(int(hm.maxsim(q, docs).argmax()), 0)

    def test_token_order_within_a_document_does_not_matter(self):
        q, docs = corpus()
        g = torch.Generator().manual_seed(1)
        permuted = [d[torch.randperm(d.shape[0], generator=g)] for d in docs]
        torch.testing.assert_close(hm.maxsim(q, permuted), hm.maxsim(q, docs), rtol=0, atol=1e-6)

    def test_shuffling_tokens_across_documents_breaks_ranking(self):
        hits_clean = hits_shuffled = 0
        for seed in range(20):
            q, docs = corpus(seed=seed)
            hits_clean += int(hm.maxsim(q, docs).argmax()) == 0
            pool = torch.cat(docs)
            pool = pool[torch.randperm(pool.shape[0], generator=torch.Generator().manual_seed(seed))]
            shuffled = list(pool.split([d.shape[0] for d in docs]))
            hits_shuffled += int(hm.maxsim(q, shuffled).argmax()) == 0
        self.assertEqual(hits_clean, 20)
        self.assertLessEqual(hits_shuffled, 6)

    def test_empty_candidate_list(self):
        self.assertEqual(hm.maxsim(unit(3, 8), []).shape, (0,))


class Int8Store(unittest.TestCase):
    def test_roundtrip_is_close_and_four_times_smaller(self):
        x = unit(500, 768)
        q, s = hm.quantize_int8(x)
        self.assertEqual((q.dtype, s.dtype), (torch.int8, torch.float16))
        back = hm.dequantize_int8(q, s)
        self.assertGreaterEqual(float(F.cosine_similarity(back, x, dim=-1).min()), 0.999)
        fp32_bytes = x.numel() * 4
        int8_bytes = q.numel() + s.numel() * 2
        self.assertEqual(int8_bytes, 500 * (768 + 2))
        self.assertGreaterEqual(fp32_bytes / int8_bytes, 3.98)

    def test_int8_scores_keep_the_ranking(self):
        q, docs = corpus(n_docs=64, dim=128)
        fp32 = hm.maxsim(q, docs)
        int8 = hm.maxsim(q, [hm.quantize_int8(d) for d in docs])
        self.assertGreaterEqual(spearman(fp32, int8), 0.999)
        self.assertLess(float((fp32 - int8).abs().max()), 0.05)

    def test_zero_vector_does_not_divide_by_zero(self):
        q, s = hm.quantize_int8(torch.zeros(2, 8))
        self.assertTrue(torch.isfinite(hm.dequantize_int8(q, s)).all())

class LongDocGate(unittest.TestCase):
    def setUp(self):
        q, docs = corpus()
        self.q = q
        self.docs = docs[1:6] + docs[:1] + docs[6:]      # the relevant document sits at dense rank 5

    def stores(self):
        return self.docs, [hm.quantize_int8(d) for d in self.docs]

    def test_closed_gate_keeps_the_dense_order(self):
        for store in self.stores():
            order, fired = hm.long_doc_order(self.q, store, top1_tokens=511)
            self.assertEqual((order, fired), (list(range(len(self.docs))), False))

    def test_open_gate_reranks_with_either_store(self):
        for store in self.stores():
            order, fired = hm.long_doc_order(self.q, store, top1_tokens=512)
            self.assertTrue(fired)
            self.assertEqual(order[0], 5)
            self.assertEqual(sorted(order), list(range(len(self.docs))))

    def test_ties_keep_the_dense_order(self):
        order, fired = hm.long_doc_order(self.q, [self.docs[0]] * 7, top1_tokens=2048)
        self.assertEqual((order, fired), (list(range(7)), True))

    def test_threshold_is_configurable_and_empty_is_safe(self):
        self.assertTrue(hm.long_doc_order(self.q, self.docs, top1_tokens=100, min_tokens=100)[1])
        self.assertEqual(hm.long_doc_order(self.q, [], top1_tokens=4096), ([], False))

    def test_wrong_cache_size_is_rejected_before_encoding(self):
        with self.assertRaisesRegex(ValueError, "one.*document"):
            hm.rerank_long_docs(None, "query", ["a", "b"], doc_tokens=[self.docs[0]], top1_tokens=512)

    def test_invalid_chunk_size_is_rejected(self):
        with self.assertRaises(ValueError):
            hm.maxsim(self.q, self.docs, chunk_size=-1)

class ReleasedWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from _load import REPO, REVISION, load
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(REPO, "model.safetensors", revision=REVISION), str):
            raise unittest.SkipTest("run an example to cache the released model first")
        cls.model = load()

    def test_token_vectors_and_rerank(self):
        docs = ["Paris is the capital and largest city of France.",
                "The mitochondria is the powerhouse of the cell.",
                "Vaccines train the immune system to recognise a pathogen without causing the disease."]
        dense_before = self.model.encode_document(docs, convert_to_tensor=True)
        toks = hm.encode_tokens(self.model, docs, "document")
        n = [len(hm._features(self.model, [self.model.prompts["document"] + d])["input_ids"][0]) - 1 for d in docs]
        self.assertEqual([t.shape[0] for t in toks], n)                     # padding and the pooled EOT slot dropped
        self.assertEqual(toks[0].shape[1], dense_before.shape[1])
        # the kept tokens are exactly the ones the dense embedding averages
        raw = hm.encode_tokens(self.model, docs, "document", normalize=False)
        pooled = F.normalize(torch.stack([t.mean(0) for t in raw]), dim=-1)
        self.assertGreater(float(F.cosine_similarity(pooled, dense_before.cpu(), dim=-1).min()), 0.9999)
        n_tok = hm.count_tokens(self.model, docs[0])
        self.assertEqual(n_tok, n[0] + 1)                                  # the gate counts the final EOT too
        self.assertEqual(hm.rerank_long_docs(self.model, "how do vaccines work", docs), ([0, 1, 2], False))  # short
        long_docs = [" ".join([docs[0]] * 60)] + docs[1:]
        self.assertGreaterEqual(hm.count_tokens(self.model, long_docs[0]), hm.LONG_DOC_TOKENS)
        order, fired = hm.rerank_long_docs(self.model, "how do vaccines work", long_docs)
        self.assertTrue(fired)
        self.assertEqual(order[0], 2)
        self.assertTrue(torch.equal(dense_before, self.model.encode_document(docs, convert_to_tensor=True)))


if __name__ == "__main__":
    unittest.main()