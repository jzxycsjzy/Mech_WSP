"""Standalone CPU-only numerical checks; run on the server, never local Windows."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if os.name == "nt":
    raise RuntimeError("Run these numerical tests on the approved server; no local model kernels")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen3Config

from external.debug_xai import adapter


class MemoryNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        adapter.patch_qwen3()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tokens = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2, ",": 3, "and": 4}, unk_token="[UNK]"))
        tokens.pre_tokenizer = WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token="[UNK]")
        config = Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                            max_position_embeddings=32, attention_dropout=0.0, tie_word_embeddings=False)
        config._attn_implementation = "eager"
        torch.manual_seed(7)
        self.model = adapter.modeling_qwen3.Qwen3ForCausalLM(config).eval()
        self.model.requires_grad_(False)
        self.model_dir = self.root / "model"
        self.model.save_pretrained(self.model_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(self.model_dir)
        self.objective = {"mode": "logit_diff", "strategy": "by_ref_token", "target_token_id": 3,
                          "ref_token_id": 4, "lrp_rule": "Attn-LRP"}

    def engine(self):
        return adapter.AttributionEngine(adapter.LocalManager(self.model, self.tokenizer, str(self.model_dir)), batch_chunk_size=2)

    def test_interactive_default_retains_graph_but_explicit_single_backward_releases_it(self):
        engine = self.engine()
        with contextlib.redirect_stdout(io.StringIO()):
            engine.compute_logits("a b a b", topk=4, exact_input_ids=[1, 2, 1, 2])
            first = engine.compute_input_attribution(self.objective)
            second = engine.compute_input_attribution(self.objective)
            np.testing.assert_array_equal(first, second)
            engine.compute_logits("a b a b", topk=4, exact_input_ids=[1, 2, 1, 2])
            single = engine.compute_input_attribution(self.objective, retain_graph=False)
            np.testing.assert_array_equal(first, single)
            engine.remove_hooks()
            matrices = list(adapter.connection_matrices(engine, adapter.stage_layout(2, "block"), 4))
            self.assertEqual(len(matrices), 2)
            with self.assertRaisesRegex(RuntimeError, "second time|freed"):
                engine.compute_input_attribution(self.objective)
        engine.reset()

    def test_adapter_single_backward_matches_retained_full_selected_and_singleton_matrices(self):
        original = adapter.AttributionEngine.compute_input_attribution
        requested = []
        def reference(engine, config, **kwargs):
            requested.append(kwargs.get("retain_graph"))
            return original(engine, config, retain_graph=True)
        def request(chunk, layers=None):
            return adapter.Request(model=self.model_dir, prompt="a b a b", target_token=",", contrast_token="and",
                                   target_token_id=3, contrast_token_id=4, exact_input_ids=(1, 2, 1, 2),
                                   device="cpu", dtype="float32", graph_format="dense_npz", chunk_size=chunk,
                                   transition_layers=layers)
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(adapter.AttributionEngine, "compute_input_attribution", reference):
                adapter.attribute(request(4), output_dir=self.root / "reference")
            adapter.attribute(request(1), output_dir=self.root / "full")
            adapter.attribute(request(4, (0,)), output_dir=self.root / "selected")
            adapter.attribute(request(2, (1,)), output_dir=self.root / "singleton")
        self.assertEqual(requested, [False])
        ref = json.loads((self.root / "reference/attribution_graph.json").read_text())
        ref_nodes = np.asarray([n["relevance"] for n in ref["nodes"]])
        errors = {}
        for name in ("full", "selected", "singleton"):
            graph = json.loads((self.root / name / "attribution_graph.json").read_text())
            nodes = np.asarray([n["relevance"] for n in graph["nodes"]])
            np.testing.assert_array_equal(nodes, ref_nodes)
            self.assertFalse(graph["metadata"]["backward_retain_graph"])
            self.assertEqual(set(graph["metadata"]["connection_chunk_sizes"]), {t["target"] for t in graph["transitions"]})
            for transition in graph["transitions"]:
                with np.load(self.root / "reference" / transition["file"]) as a, np.load(self.root / name / transition["file"]) as b:
                    np.testing.assert_allclose(a["matrix"], b["matrix"], rtol=1e-5, atol=1e-6)
                    errors[name + ":" + transition["target"]] = float(np.max(np.abs(a["matrix"] - b["matrix"])))
        print("NUMERICAL_DIFFERENCES=" + json.dumps(errors, sort_keys=True), flush=True)


if __name__ == "__main__":
    unittest.main()
