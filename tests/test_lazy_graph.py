"""Pure artifact/query tests: no model weights, torch or graph kernels are loaded."""

import copy
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from lrp_editing.graph_access import inspect_graph
from lrp_editing.io import file_hash


def fixture_graph(root, layers=(1,)):
    stages = [{"id": "embedding", "layer": -1, "site": "embedding"}]
    stages.extend({"id": f"L{i}.post", "layer": i, "site": "post"} for i in range(3))
    pairs = [{"source": stages[i]["id"], "target": stages[i + 1]["id"]} for i in layers]
    coverage = {
        "schema": "debug-xai.transition-coverage.v1", "mode": "selective_lazy",
        "full_model_forward_backward": True, "all_stage_nodes": True,
        "requested_layers": list(layers), "computed_transitions": pairs,
        "total_transitions": 3, "expected_stored_edges": len(layers) * 4,
    }
    graph = {
        "schema": "debug-xai.residual-token-dense-graph.v1",
        "metadata": {
            "current_parent": {"candidate_id": "parent", "base_fingerprint": "base",
                               "loaded_fingerprint": "loaded", "overlays": {}},
            "objective": "target_logit", "score": 1.0, "target": {"id": 9},
            "contrast": None, "exact_input_ids": [1, 2], "num_tokens": 2,
            "stages": stages, "tokens": [{"index": 0}, {"index": 1}],
            "expected_nodes": 8, "expected_edges": len(layers) * 4,
            "pruning": {"node_threshold": 0, "edge_threshold": 0},
            "transition_coverage": coverage, "dtype": "float32", "device": "cuda:0",
        },
        "nodes": [{"id": f"{s['id']}:{i}", "relevance": float(i)}
                  for s in stages for i in range(2)],
        "statistics": {"nodes": 8, "edges": len(layers) * 4, "transitions": len(layers)},
        "transitions": [],
    }
    root.mkdir(parents=True, exist_ok=True)
    for i, pair in zip(layers, pairs):
        archive = root / f"transition_{i:03d}.npz"
        np.savez_compressed(archive, matrix=np.array([[0, 0], [-2, 3]], dtype=np.float32))
        graph["transitions"].append({**pair, "file": archive.name,
                                     "sha256": file_hash(archive), "shape": [2, 2], "dtype": "float32"})
    path = root / "attribution_graph.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    return path, graph


class SelectiveQueryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path, self.graph = fixture_graph(self.root / "original")

    def test_summary_exposes_all_nodes_and_honest_selective_coverage(self):
        summary = inspect_graph(self.path)
        self.assertEqual(len(summary["layers"]), 4)
        self.assertEqual(summary["transition_coverage"]["requested_layers"], [1])
        self.assertEqual(summary["transition_coverage"]["expected_stored_edges"], 4)

    def test_uncomputed_incoming_never_looks_like_zero_relevance(self):
        with self.assertRaisesRegex(ValueError, "not computed|uncomputed|unavailable"):
            inspect_graph(self.path, view="incoming", node_id="L2.post:1")
        self.assertEqual(inspect_graph(self.path, view="incoming", node_id="embedding:0")["edges"], [])

    def test_lazy_query_uses_separate_archive_and_never_mutates_original(self):
        before = file_hash(self.path)
        cached_path, cached = fixture_graph(self.root / "cache", (2,))
        calls = []

        def ensure(path, stage):
            calls.append((path, stage))
            return cached_path, cached["transitions"][0]

        result = inspect_graph(self.path, view="incoming", node_id="L2.post:1", ensure_transition=ensure)
        self.assertEqual([edge["weight"] for edge in result["edges"]], [3, -2])
        self.assertEqual(calls, [(self.path, "L2.post")])
        self.assertEqual(result["transition_status"], "lazy_cached")
        self.assertEqual(file_hash(self.path), before)

    def test_prebuilt_edges_do_not_call_lazy_worker_and_keep_exact_zeros(self):
        def unwanted(*args):
            self.fail("A prebuilt transition must not trigger reconstruction")

        result = inspect_graph(self.path, view="edges", node_id="L1.post:0", ensure_transition=unwanted)
        self.assertEqual([edge["weight"] for edge in result["edges"]], [0, 0])

    def test_lazy_callback_cannot_return_wrong_transition(self):
        with self.assertRaisesRegex(ValueError, "transition|identity"):
            inspect_graph(self.path, view="incoming", node_id="L2.post:1",
                          ensure_transition=lambda *args: (self.path, self.graph["transitions"][0]))


class SelectiveStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_requested_destination_blocks_select_incoming_adjacent_transitions(self):
        from external.debug_xai.graph_storage import selected_transitions

        stages = [{"id": "embedding", "layer": -1, "site": "embedding"}]
        stages.extend({"id": f"L{i}.post", "layer": i, "site": "post"} for i in range(28))
        pairs = selected_transitions(stages, [12, 13, 14])
        self.assertEqual([(a["id"], b["id"]) for a, b in pairs],
                         [("L11.post", "L12.post"), ("L12.post", "L13.post"), ("L13.post", "L14.post")])
        self.assertEqual(len(selected_transitions(stages, None)), 28)
        for invalid in ([28], [-1], [True], [12, 12], []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                selected_transitions(stages, invalid)

    def test_dense_writer_retains_all_stages_and_only_requested_full_matrices(self):
        from external.debug_xai.graph_storage import write_dense_graph, validate_dense_graph

        _, graph = fixture_graph(self.root / "fixture")
        target = self.root / "written" / "attribution_graph.json"
        target.parent.mkdir()
        stats = write_dense_graph(target, graph["metadata"], graph["nodes"],
                                  [("L0.post", "L1.post", np.array([[0, 0], [-2, 3]]))])
        stored = json.loads(target.read_text())
        self.assertEqual(stats["nodes"], 8)
        self.assertEqual(stats["edges"], 4)
        self.assertEqual(stats["zero_edges"], 2)
        self.assertEqual(len(stored["transitions"]), 1)
        self.assertEqual(stored["transitions"][0]["file"], "transition_001.npz")
        validate_dense_graph(stored)

    def test_dense_writer_fails_missing_extra_or_wrong_transition(self):
        from external.debug_xai.graph_storage import write_dense_graph

        _, graph = fixture_graph(self.root / "fixture")
        matrix = np.zeros((2, 2))
        for matrices in ([], [("embedding", "L0.post", matrix)],
                         [("L0.post", "L1.post", matrix)] * 2):
            with self.subTest(matrices=matrices), self.assertRaises(ValueError):
                write_dense_graph(self.root / "bad.json", graph["metadata"], graph["nodes"], matrices)

    def test_verifier_rejects_missing_nodes_and_false_coverage(self):
        from external.debug_xai.graph_storage import validate_dense_graph

        _, valid = fixture_graph(self.root)
        validate_dense_graph(valid)
        for change in (lambda g: g["nodes"].pop(),
                       lambda g: g["transitions"].clear(),
                       lambda g: g["metadata"]["transition_coverage"].update(requested_layers=[2]),
                       lambda g: g["metadata"].update(expected_edges=12),
                       lambda g: g["nodes"].__setitem__(0, g["nodes"][1])):
            graph = copy.deepcopy(valid)
            change(graph)
            with self.assertRaises(ValueError):
                validate_dense_graph(graph)


def complete_identity(graph):
    graph["metadata"].update({
        "model_path": "model", "model_config_sha256": "config", "model_weights_sha256": {"a.safetensors": "weights"},
        "tokenizer_file_sha256": {"tokenizer.json": "tokenizer"}, "implementation_sha256": "adapter",
        "source_manifest_sha256": "source", "actual_dtype": "torch.float32", "actual_device": "cuda:0",
        "lrp_rule": "Attn-LRP", "attention_implementation": "eager", "granularity": "block",
        "environment": {"torch": "test", "transformers": "test"},
    })


class ReplayIdentityTests(unittest.TestCase):
    def test_replay_rejects_candidate_context_objective_dtype_base_and_worker_changes(self):
        from external.debug_xai.lazy_graph import replay_identity, validate_replay_identity

        with tempfile.TemporaryDirectory() as root:
            _, graph = fixture_graph(Path(root))
        complete_identity(graph)
        original = replay_identity(graph["metadata"])
        validate_replay_identity(graph["metadata"], original)
        mutations = [
            lambda m: m["current_parent"].update(candidate_id="edited"),
            lambda m: m["current_parent"].update(base_fingerprint="other-base"),
            lambda m: m.update(exact_input_ids=[2, 1]),
            lambda m: m.update(target={"id": 8}),
            lambda m: m.update(contrast={"id": 8}),
            lambda m: m.update(dtype="bfloat16"),
            lambda m: m.update(device="cpu"),
            lambda m: m.update(model_weights_sha256={"a.safetensors": "changed"}),
            lambda m: m.update(implementation_sha256="changed"),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(graph["metadata"])
            mutate(changed)
            with self.assertRaisesRegex(ValueError, "identity"):
                validate_replay_identity(changed, original)

    def test_linux_replay_paths_cannot_escape_approved_server_root(self):
        from external.debug_xai.lazy_graph import validate_replay_paths

        with tempfile.TemporaryDirectory() as root:
            approved = Path(root) / "approved"
            approved.mkdir()
            request = {"model": str(approved / "model"), "parent_manifest": str(approved / "candidate.json"),
                       "blob_root": str(approved / "blobs")}
            validate_replay_paths(request, approved / "graph.json", approved / "code", approved / "python", approved_root=approved)
            with self.assertRaisesRegex(ValueError, "approved|root"):
                validate_replay_paths({**request, "blob_root": root}, approved / "graph.json", approved / "code", approved / "python", approved_root=approved)


class LazyOrchestrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_fresh_case_attribution import modules

        cls.online_module, cls.edited_module = modules()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.online = object.__new__(self.online_module.OnlineAttribution)
        self.online.config = {"device": "cuda:0", "max_tokens": 30, "chunk_size": 2,
                              "timeout_seconds": 50, "prebuild_transition_layers": [1],
                              "worker_python": str(self.root / "python")}
        self.online.root = self.root
        self.online.event = lambda *a, **k: None

    def test_config_selective_layer_ids_and_explicit_worker_are_validated(self):
        self.assertEqual(self.online_module.validate_online(self.online.config), self.online.config)
        for layers in ([], [-1], [True], [1, 1], "1"):
            with self.assertRaises(ValueError):
                self.online_module.validate_online({**self.online.config, "prebuild_transition_layers": layers})

    def test_verify_accepts_selective_graph_and_rejects_missing_requested_transition(self):
        path, graph = fixture_graph(self.root)
        manifest = {"status": "complete", "files": {path.name: {"sha256": file_hash(path)}}}
        for item in graph["transitions"]:
            manifest["files"][item["file"]] = {"sha256": item["sha256"]}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(self.online.verify_graph(self.root, "parent")["statistics"]["edges"], 4)
        graph["transitions"] = []
        path.write_text(json.dumps(graph))
        manifest["files"][path.name]["sha256"] = file_hash(path)
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            self.online.verify_graph(self.root, "parent")

    def test_lazy_work_is_excluded_from_editor_deadline_even_on_failure(self):
        credited = []
        self.online.config = {}
        self.online.ensure_transition = lambda *args: (self.root / "cache.json", {"target": "L2.post"})
        editor = self.edited_module.EditedAttribution(self.online, types.SimpleNamespace(revision=3),
                                                     "parent", [], credit_overhead=credited.append)
        with patch.object(self.edited_module.time, "monotonic", side_effect=[10.0, 15.0]):
            result = editor.ensure_transition(self.root / "graph.json", "L2.post")
        self.assertEqual(result[1]["target"], "L2.post")
        self.assertEqual(credited, [5.0])
        def fail(*args):
            raise ValueError("worker failed")
        self.online.ensure_transition = fail
        with patch.object(self.edited_module.time, "monotonic", side_effect=[20.0, 27.0]):
            with self.assertRaisesRegex(ValueError, "worker failed"):
                editor.ensure_transition(self.root / "graph.json", "L2.post")
        self.assertEqual(credited, [5.0, 7.0])

    def test_lazy_cache_replays_exact_identity_once_and_preserves_original_receipts(self):
        from external.debug_xai.lazy_graph import write_reconstruction_recipe

        original, graph = fixture_graph(self.root / "original")
        complete_identity(graph)
        graph["metadata"]["model_path"] = str(self.root / "model")
        original.write_text(json.dumps(graph))
        candidate = original.parent / "candidate.json"
        candidate.write_text('{"__base_fingerprint__":"base"}')
        request = {"model": str(self.root / "model"), "parent_manifest": str(candidate),
                   "blob_root": str(self.root / "blobs"), "candidate_id": "parent",
                   "exact_input_ids": [1, 2], "target_token_id": 9, "contrast_token_id": None,
                   "dtype": "float32", "device": "cuda:0", "transition_layers": [1]}
        write_reconstruction_recipe(original.parent, request, graph["metadata"], self.root / "python")

        def seal(path, data):
            files = [path, *(path.parent / item["file"] for item in data["transitions"])]
            files.extend(p for name in ("candidate.json", "reconstruction.json") if (p := path.parent / name).exists())
            (path.parent / "manifest.json").write_text(json.dumps({"status": "complete", "files":
                {p.name: {"sha256": file_hash(p)} for p in files}}))

        seal(original, graph)
        before = {p.name: file_hash(p) for p in original.parent.iterdir()}
        calls = []

        for failure, error_type in ((subprocess.TimeoutExpired("worker", 50), TimeoutError),
                                    (subprocess.CalledProcessError(1, "worker"), ValueError)):
            def fail_worker(*args, **kwargs):
                raise failure
            self.online.run_graph = fail_worker
            with patch("external.debug_xai.lazy_graph.validate_replay_paths"), self.assertRaises(error_type):
                self.online.ensure_transition(original, "L2.post")
            self.assertEqual(list(self.root.rglob("completed.json")), [])
            self.assertEqual({p.name: file_hash(p) for p in original.parent.iterdir()}, before)

        def run_graph(directory, replay, expected, **kwargs):
            calls.append((replay, expected, kwargs))
            path, cached = fixture_graph(directory / "graph_attempt_001", (2,))
            for key, value in graph["metadata"].items():
                if key not in ("transition_coverage", "expected_edges"):
                    cached["metadata"][key] = value
            path.write_text(json.dumps(cached))
            seal(path, cached)
            return path.parent, cached

        self.online.run_graph = run_graph
        with patch("external.debug_xai.lazy_graph.validate_replay_paths"):
            first_path, transition = self.online.ensure_transition(original, "L2.post")
            second_path, _ = self.online.ensure_transition(original, "L2.post")
        self.assertEqual(first_path, second_path)
        self.assertEqual(transition["target"], "L2.post")
        self.assertEqual(len(calls), 1)
        replay, expected, options = calls[0]
        self.assertEqual(replay["transition_layers"], [2])
        self.assertEqual(replay["exact_input_ids"], [1, 2])
        self.assertEqual(replay["candidate_id"], "parent")
        self.assertEqual(replay["target_token_id"], 9)
        self.assertEqual(replay["expected_identity"]["current_parent"]["base_fingerprint"], "base")
        self.assertEqual(options["worker_python"], str(self.root / "python"))
        self.assertEqual(expected, 1.0)
        self.assertEqual({p.name: file_hash(p) for p in original.parent.iterdir()}, before)
        (first_path.parent / transition["file"]).write_bytes(b"corrupt")
        with patch("external.debug_xai.lazy_graph.validate_replay_paths"), self.assertRaisesRegex(ValueError, "checksum"):
            self.online.ensure_transition(original, "L2.post")


if __name__ == "__main__":
    unittest.main()
