"""Focused CPU tests; only tiny randomly initialized local checkpoints are used."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen3Config

from external.debug_xai import adapter
from external.debug_xai.cli import _text


class TokenTextTests(unittest.TestCase):
    def test_exact_single_token_and_leading_space(self):
        class TokenizerStub:
            def encode(self, text, **kwargs):
                return {" and": [7], "and": [8], "two tokens": [9, 10], "": []}[text]

            def decode(self, ids, **kwargs):
                return {7: " and", 8: "and"}[ids[0]]

            def convert_ids_to_tokens(self, token_id):
                return {7: "Ġand", 8: "and"}[token_id]

        tokenizer = TokenizerStub()
        self.assertEqual(adapter.resolve_token(tokenizer, " and", name="target")["id"], 7)
        self.assertEqual(adapter.resolve_token(tokenizer, "and", name="target")["id"], 8)
        for text in ("two tokens", ""):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "exactly one"):
                adapter.resolve_token(tokenizer, text, name="target")


class CPUIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        adapter.patch_qwen3()

    def setUp(self):
        self.root = Path(__file__).parent / ".test-work" / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        backend = Tokenizer(
            WordLevel({"[UNK]": 0, "a": 1, "b": 2, ",": 3, "and": 4}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        self.config = Qwen3Config(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        self.config._attn_implementation = "eager"
        torch.manual_seed(7)
        self.model = adapter.modeling_qwen3.Qwen3ForCausalLM(self.config).eval()
        self.model.requires_grad_(False)
        self.model_dir = self.root / "hashed_checkpoint_without_model_name"
        self.model.save_pretrained(self.model_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(self.model_dir)

    def tearDown(self):
        shutil.rmtree(self.root)
        with contextlib.suppress(OSError):
            self.root.parent.rmdir()

    def request(self, **kwargs):
        return adapter.Request(
            model=self.model_dir,
            prompt="a ",
            error_prefix="b",
            target_token=",",
            contrast_token="and",
            **kwargs,
        )

    def test_dry_run_and_reject_invalid_inputs(self):
        result = adapter.attribute(self.request(), output_dir=None, dry_run=True)
        self.assertFalse(result["weights_loaded"])
        self.assertEqual(result["context"], "a b")
        self.assertEqual(result["tokens"][1]["segment"], "error_prefix")
        self.assertEqual(result["expected_edges"], 8)
        with self.assertRaisesRegex(ValueError, "No truncation"):
            adapter.prepare(self.request(max_tokens=1))
        invalid = adapter.Request(
            model=self.model_dir, prompt="a", target_token=",", contrast_token=","
        )
        with self.assertRaisesRegex(ValueError, "same token"):
            adapter.prepare(invalid)
        self.assertFalse(torch.cuda.is_initialized())

    def test_projection_relevance_matches_graph_and_preserves_base(self):
        graph_dir = self.root / "reference"
        with contextlib.redirect_stdout(io.StringIO()):
            adapter.attribute(self.request(), output_dir=graph_dir)
        weights = self.model_dir / "model.safetensors"
        before = adapter._sha256(weights)
        output = self.root / "projections"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "external.debug_xai.parameter_evidence",
                "--request",
                str(graph_dir / "request.json"),
                "--reference-graph",
                str(graph_dir / "attribution_graph.json"),
                "--output-dir",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        evidence = json.loads((output / "parameter_evidence.json").read_text())
        self.assertEqual(adapter._sha256(weights), before)
        self.assertEqual(len(evidence["modules"]), 4)
        self.assertLess(evidence["metadata"]["unpatched_forward_max_abs_error"], 2e-5)
        self.assertFalse(evidence["metadata"]["parameter_gradients"])
        with np.load(output / "module_relevance.npz", allow_pickle=False) as arrays:
            for module in evidence["modules"]:
                name = module["module"]
                width = module["weight_shape"][1]
                self.assertEqual(arrays[f"{name}.last_relevance"].shape, (width,))
                self.assertEqual(arrays[f"{name}.token_relevance"].shape, (2,))
                self.assertAlmostEqual(
                    float(arrays[f"{name}.sum_relevance"].sum()),
                    float(arrays[f"{name}.token_relevance"].sum()),
                    places=6,
                )
                if name.endswith(".o_proj"):
                    np.testing.assert_allclose(
                        arrays[f"{name}.last_relevance"].reshape(2, 8).sum(-1),
                        arrays[f"{name}.last_head_relevance"],
                        atol=1e-7,
                    )
        manifest = json.loads((output / "manifest.json").read_text())
        for name, record in manifest["files"].items():
            self.assertEqual(adapter._sha256(output / name), record["sha256"])

    def test_complete_graph_and_single_backward_for_both_granularities(self):
        for granularity, expected_stages in (("block", 3), ("subblock", 5)):
            with self.subTest(granularity=granularity), contextlib.redirect_stdout(io.StringIO()):
                output = self.root / granularity
                result = adapter.attribute(self.request(granularity=granularity), output_dir=output)
                self.assertEqual(result["status"], "complete")
                graph = json.loads((output / "attribution_graph.json").read_text())
                inputs = json.loads((output / "input_attribution.json").read_text())
                self.assertEqual(len(graph["nodes"]), expected_stages * 2)
                self.assertEqual(len(graph["edges"]), (expected_stages - 1) * 4)
                self.assertEqual(result["graph"]["edges"], len(graph["edges"]))
                self.assertGreater(result["graph"]["zero_edges"], 0)
                self.assertEqual(
                    [node["relevance"] for node in graph["nodes"] if node["site"] == "embedding"],
                    inputs["relevance"],
                )
                self.assertAlmostEqual(
                    inputs["metadata"]["score"],
                    inputs["metadata"]["target_logit"] - inputs["metadata"]["contrast_logit"],
                    places=6,
                )
                for stage in graph["metadata"]["stages"][:-1]:
                    stage_nodes = [
                        node for node in graph["nodes"] if node["id"].startswith(stage["id"] + ":")
                    ]
                    for node in stage_nodes:
                        incoming_contributions = sum(
                            edge["weight"]
                            for edge in graph["edges"]
                            if edge["source"] == node["id"]
                        )
                        self.assertAlmostEqual(incoming_contributions, node["relevance"], places=5)
                for edge in graph["edges"]:
                    source_index = int(edge["source"].rsplit(":", 1)[1])
                    target_index = int(edge["target"].rsplit(":", 1)[1])
                    if source_index > target_index:
                        self.assertEqual(edge["weight"], 0.0)
                self.assertFalse((output / "attribution_graph.partial.json").exists())
                with self.assertRaises(FileExistsError):
                    adapter.attribute(self.request(granularity=granularity), output_dir=output)
        self.assertFalse(torch.cuda.is_initialized())

    def test_lossless_dense_graph_matches_every_json_edge(self):
        with contextlib.redirect_stdout(io.StringIO()):
            adapter.attribute(self.request(), output_dir=self.root / "json")
            adapter.attribute(
                self.request(graph_format="dense_npz", exact_input_ids=(1, 2)),
                output_dir=self.root / "dense",
            )
        reference = json.loads((self.root / "json/attribution_graph.json").read_text())
        dense = json.loads((self.root / "dense/attribution_graph.json").read_text())
        self.assertEqual(reference["statistics"], dense["statistics"])
        self.assertTrue(dense["metadata"]["token_ids_authoritative"])
        for item in dense["transitions"]:
            with np.load(self.root / "dense" / item["file"], allow_pickle=False) as archive:
                matrix = archive["matrix"]
            for edge in reference["edges"]:
                if edge["source"].rsplit(":", 1)[0] == item["source"]:
                    row = int(edge["target"].rsplit(":", 1)[1])
                    column = int(edge["source"].rsplit(":", 1)[1])
                    self.assertEqual(float(matrix[row, column]), edge["weight"])

    def test_reconstruction_preserves_causal_forward_and_retained_activations(self):
        manager = adapter.LocalManager(self.model, self.tokenizer, str(self.model_dir))
        engine = adapter.AttributionEngine(manager, batch_chunk_size=1)
        with contextlib.redirect_stdout(io.StringIO()):
            engine.compute_logits("a b a", topk=4, capture_mid=True)
            engine.compute_input_attribution(
                {
                    "mode": "logit_diff",
                    "strategy": "by_ref_token",
                    "target_token_id": 3,
                    "ref_token_id": 4,
                }
            )
        stages = adapter.stage_layout(2, "subblock")
        tensors = [engine.input_embeddings]
        for layer in self.model.model.layers:
            tensors.extend((layer.post_attention_layernorm.mid_activation, layer.output))
        before = [(value, value.detach().clone(), value.grad.clone()) for value in tensors]
        engine.remove_hooks()
        position_ids = torch.arange(3)[None, :]
        for index, layer in enumerate(self.model.model.layers):
            source = (
                engine.input_embeddings if index == 0 else self.model.model.layers[index - 1].output
            )
            rotary = self.model.model.rotary_emb(source, position_ids)
            actual_mid = manager.decomposer.forward_part1(layer, source.detach(), rotary)
            torch.testing.assert_close(actual_mid, layer.post_attention_layernorm.mid_activation)
            actual_post = manager.decomposer.forward_part2(layer, actual_mid)
            torch.testing.assert_close(actual_post, layer.output)
        with contextlib.redirect_stdout(io.StringIO()):
            matrices = list(adapter.connection_matrices(engine, stages, 3))
        self.assertEqual(len(matrices), 4)
        for source, _target, matrix in matrices:
            np.testing.assert_array_equal(np.triu(matrix, 1), np.zeros_like(matrix))
            if source.endswith(".mid"):
                np.testing.assert_array_equal(
                    matrix - np.diag(np.diag(matrix)), np.zeros_like(matrix)
                )
        for value, activation, gradient in before:
            torch.testing.assert_close(value, activation)
            torch.testing.assert_close(value.grad, gradient)
        engine.reset()

    def test_nonfinite_and_missing_graph_results_fail_closed(self):
        metadata = {"num_tokens": 1, "stages": [{"id": "embedding"}, {"id": "L0.post"}]}
        nodes = [{"id": "embedding:0"}, {"id": "L0.post:0"}]
        for matrix in ([[float("nan")]], [[float("inf")]]):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                adapter.write_graph(
                    self.root / "invalid.json", metadata, nodes, [("embedding", "L0.post", matrix)]
                )
        with self.assertRaisesRegex(ValueError, "Missing"):
            adapter.write_graph(self.root / "missing.json", metadata, nodes, [])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            adapter._finite([float("nan")], "test relevance")
        broken_matrices = iter([("embedding", "L0.post", np.full((2, 2), np.nan))])
        output = self.root / "failed-run"
        with (
            patch.object(adapter, "connection_matrices", return_value=broken_matrices),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "Nonfinite"),
        ):
            adapter.attribute(self.request(), output_dir=output)
        self.assertEqual(json.loads((output / "failure.json").read_text())["status"], "failed")
        self.assertFalse((output / "manifest.json").exists())
        self.assertFalse((output / "attribution_graph.json").exists())

    def test_prompt_file_preserves_crlf_and_trailing_space(self):
        path = self.root / "prompt.txt"
        path.write_bytes(b"a\r\nb ")
        self.assertEqual(_text(None, path), "a\r\nb ")


if __name__ == "__main__":
    unittest.main()
