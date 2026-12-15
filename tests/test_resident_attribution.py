"""CPU numerical lifecycle tests for the shared resident Qwen3 attribution model."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GenerationConfig, PreTrainedTokenizerFast, Qwen3Config

from external.debug_xai import adapter
from external.debug_xai.current_weights import fingerprint

try:
    from external.debug_xai.resident import ResidentAttributor
except ModuleNotFoundError as error:
    if error.name != "external.debug_xai.resident":
        raise
    ResidentAttributor = None


class ResidentAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        raw = Tokenizer(WordLevel(
            {"[UNK]": 0, "a": 1, "b": 2, ",": 3, "and": 4}, unk_token="[UNK]"
        ))
        raw.pre_tokenizer = WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
        config = Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=24,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=8, max_position_embeddings=32, attention_dropout=0.0,
                            tie_word_embeddings=False)
        config._attn_implementation = "eager"
        torch.manual_seed(7)
        self.model = adapter.modeling_qwen3.Qwen3ForCausalLM(config).eval()
        self.model.requires_grad_(False)
        self.model_dir = self.root / "model"
        self.model.save_pretrained(self.model_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(self.model_dir)
        self.parameters = dict(self.model.named_parameters())
        self.base_fingerprint = fingerprint(self.model)
        self.blobs = self.root / "blobs"
        self.blobs.mkdir()
        self.sequence = 0

    def resident(self, allowed_layers=(0, 1)):
        self.assertIsNotNone(
            ResidentAttributor, "ResidentAttributor must support a supplied resident model"
        )
        return ResidentAttributor(
            self.model, self.tokenizer, self.model_dir, allowed_layers=allowed_layers
        )

    def request(self, changes=None):
        components = {name: "base" for name in self.parameters}
        components["__base_fingerprint__"] = self.base_fingerprint
        for name, value in (changes or {}).items():
            path = self.blobs / "pending.safetensors"
            save_file({"value": value.detach().cpu().contiguous()}, path)
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            path.replace(self.blobs / (checksum + ".safetensors"))
            components[name] = "sha256:" + checksum
        payload = json.dumps(components, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        identity = "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
        manifest = self.root / (identity[7:] + ".json")
        manifest.write_text(payload)
        return adapter.Request(model=self.model_dir, prompt="a b a b", target_token=",",
                               target_token_id=3, contrast_token_id=4,
                               exact_input_ids=(1, 2, 1, 2), device="cpu", dtype="float32",
                               graph_format="dense_npz", chunk_size=2, threads=1,
                               transition_layers=(0,), parent_manifest=manifest,
                               blob_root=self.blobs, candidate_id=identity)

    def attribute(self, resident, request):
        self.sequence += 1
        output = self.root / ("graph_" + str(self.sequence))
        with contextlib.redirect_stdout(io.StringIO()):
            result = resident.attribute(request, output_dir=output)
        self.assertEqual(result["status"], "complete")
        return json.loads((output / "attribution_graph.json").read_text())

    def assert_clean(self):
        for module in self.model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(hasattr(module, "output"))
            self.assertFalse(hasattr(module, "mid_activation"))
        self.assertTrue(all(parameter.grad is None for parameter in self.parameters.values()))

    def generate(self):
        with torch.inference_mode():
            return self.model.generate(input_ids=torch.tensor([[1, 2, 1, 2]]),
                generation_config=GenerationConfig(do_sample=False, max_new_tokens=2,
                    use_cache=True, pad_token_id=0), use_model_defaults=False).tolist()

    def test_repeated_attribution_keeps_parameters_and_generation_without_reload(self):
        resident = self.resident()
        addresses = {name: (id(p), p.data_ptr()) for name, p in self.parameters.items()}
        before = self.generate()
        with patch.object(
            adapter.modeling_qwen3.Qwen3ForCausalLM, "from_pretrained",
            side_effect=AssertionError("resident requests must not reload the model"),
        ):
            first = self.attribute(resident, self.request())
            self.assert_clean()
            second = self.attribute(resident, self.request())
        self.assertEqual(before, self.generate())
        self.assertEqual(
            addresses, {name: (id(p), p.data_ptr()) for name, p in self.parameters.items()}
        )
        np.testing.assert_array_equal([n["relevance"] for n in first["nodes"]],
                                      [n["relevance"] for n in second["nodes"]])
        self.assert_clean()

    def test_lazy_base_objective_temporarily_restores_base_then_recovers_live_edit(self):
        resident = self.resident()
        baseline = self.attribute(resident, self.request())
        name = "model.layers.0.mlp.down_proj.weight"
        with torch.no_grad():
            self.parameters[name].add_(0.07)
        edited = self.parameters[name].clone()
        replay = self.attribute(resident, self.request())
        self.assertTrue(torch.equal(self.parameters[name], edited))
        self.assertEqual(
            replay["metadata"]["current_parent"]["loaded_fingerprint"], self.base_fingerprint
        )
        np.testing.assert_array_equal([n["relevance"] for n in baseline["nodes"]],
                                      [n["relevance"] for n in replay["nodes"]])
        self.assert_clean()

    def test_different_candidate_clears_old_overlay_and_restores_the_callers_weights(self):
        resident = self.resident()
        a = "model.layers.0.mlp.down_proj.weight"
        b = "model.layers.1.mlp.down_proj.weight"
        base_a, base_b = self.parameters[a].clone(), self.parameters[b].clone()
        next_b = base_b + 0.11
        with torch.no_grad():
            self.parameters[b].copy_(next_b)
        expected_fingerprint = fingerprint(self.model)
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.tensor([[1, 2, 1, 2]]), use_cache=False
            ).logits[0, -1]
            expected_score = float(logits[3] - logits[4])
        with torch.no_grad():
            self.parameters[b].copy_(base_b)
            self.parameters[a].add_(0.07)
        caller_a = self.parameters[a].clone()
        graph = self.attribute(resident, self.request({b: next_b}))
        self.assertEqual(
            graph["metadata"]["current_parent"]["loaded_fingerprint"], expected_fingerprint
        )
        self.assertAlmostEqual(graph["metadata"]["score"], expected_score, places=6)
        self.assertTrue(torch.equal(self.parameters[a], caller_a))
        self.assertTrue(torch.equal(self.parameters[b], base_b))
        self.assertFalse(torch.equal(self.parameters[a], base_a))
        self.assert_clean()

    def test_failure_after_backward_cleans_graph_and_restores_live_weights(self):
        resident = self.resident()
        name = "model.layers.0.mlp.down_proj.weight"
        with torch.no_grad():
            self.parameters[name].add_(0.07)
        before = self.parameters[name].clone()
        original = adapter.AttributionEngine.compute_input_attribution
        def fail_after_backward(engine, *args, **kwargs):
            original(engine, *args, **kwargs)
            raise RuntimeError("injected after backward")
        with patch.object(
            adapter.AttributionEngine, "compute_input_attribution", fail_after_backward
        ):
            with self.assertRaisesRegex(RuntimeError, "injected after backward"):
                self.attribute(resident, self.request())
        self.assertTrue(torch.equal(self.parameters[name], before))
        self.assert_clean()
        self.attribute(resident, self.request({name: before}))
        self.assert_clean()

    def test_rejects_an_overlay_outside_editable_layers_without_mutation(self):
        resident = self.resident(allowed_layers=(0,))
        name = "model.layers.1.mlp.down_proj.weight"
        before = self.parameters[name].clone()
        with self.assertRaisesRegex(ValueError, "allowed|editable|scope"):
            self.attribute(resident, self.request({name: before + 0.1}))
        self.assertTrue(torch.equal(self.parameters[name], before))
        self.assert_clean()

    def test_request_restores_generation_configuration_on_success_and_failure(self):
        resident = self.resident()
        self.model.config.use_cache = True
        self.model.config.return_dict = False
        self.attribute(resident, self.request())
        self.assertTrue(self.model.config.use_cache)
        self.assertFalse(self.model.config.return_dict)
        with patch.object(adapter.AttributionEngine, "compute_input_attribution",
                          side_effect=RuntimeError("injected configuration failure")):
            with self.assertRaisesRegex(RuntimeError, "injected configuration failure"):
                self.attribute(resident, self.request())
        self.assertTrue(self.model.config.use_cache)
        self.assertFalse(self.model.config.return_dict)
        self.assert_clean()

    def test_resident_graph_matches_the_preserved_isolated_loading_path(self):
        resident = self.resident()
        request = self.request()
        shared = self.attribute(resident, request)
        reference_dir = self.root / "isolated_reference"
        with contextlib.redirect_stdout(io.StringIO()):
            adapter.attribute(request, output_dir=reference_dir)
        reference = json.loads((reference_dir / "attribution_graph.json").read_text())
        self.assertEqual(
            shared["metadata"]["current_parent"], reference["metadata"]["current_parent"]
        )
        np.testing.assert_array_equal([n["relevance"] for n in shared["nodes"]],
                                      [n["relevance"] for n in reference["nodes"]])
        for transition in shared["transitions"]:
            with (
                np.load(self.root / "graph_1" / transition["file"]) as a,
                np.load(reference_dir / transition["file"]) as b,
            ):
                np.testing.assert_allclose(a["matrix"], b["matrix"], rtol=1e-6, atol=1e-6)
        self.assert_clean()

    def test_request_can_enable_grad_inside_inference_mode_without_leaking_it(self):
        resident = self.resident()
        request = self.request()
        with torch.inference_mode():
            self.attribute(resident, request)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())
        self.assert_clean()

    def test_only_mutated_live_parameters_invalidate_the_hash_cache(self):
        from external.debug_xai import resident as resident_module
        resident = self.resident()
        pointers = {p.data_ptr(): name for name, p in self.parameters.items()}
        hashed_live_parameters = []
        real_hash = resident_module._tensor_hash
        def observe_hash(tensor):
            if tensor.data_ptr() in pointers:
                hashed_live_parameters.append(pointers[tensor.data_ptr()])
            return real_hash(tensor)
        with patch.object(resident_module, "_tensor_hash", observe_hash):
            self.attribute(resident, self.request())
            self.assertEqual(hashed_live_parameters, [])
            name = "model.layers.0.mlp.down_proj.weight"
            with torch.no_grad():
                self.parameters[name].add_(0.07)
            self.attribute(resident, self.request({name: self.parameters[name]}))
        self.assertEqual(hashed_live_parameters, [name])
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
