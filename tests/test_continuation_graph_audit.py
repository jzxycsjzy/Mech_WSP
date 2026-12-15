"""Pure artifact audit regressions; no weights, model imports, or GPU work."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
REFERENCE = CODE / "experiments" / "reference" / "backend_cutover" / "continuation.py"
spec = importlib.util.spec_from_file_location("continuation_graph_audit", REFERENCE)
continuation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(continuation)

from external.debug_xai.lazy_graph import write_reconstruction_recipe


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def seal(directory):
    files = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
             for p in directory.iterdir() if p.name != "manifest.json"}
    write(directory / "manifest.json", {"schema": "debug-xai.run.v1", "status": "complete",
                                         "finite_values": True, "files": files})


def bundle(run_dir, *, layers=None):
    directory = run_dir / "online_attribution/key/graph_attempt_001"
    directory.mkdir(parents=True)
    components = {"__base_fingerprint__": "base-fingerprint", "model.weight": "base"}
    candidate = "sha256:" + digest(components)
    stages = [{"id": "embedding", "layer": -1, "site": "embedding"}] + [
        {"id": f"L{i}.post", "layer": i, "site": "post"} for i in range(28)
    ]
    selected = list(range(28)) if layers is None else list(layers)
    pairs = [{"source": stages[i]["id"], "target": stages[i + 1]["id"]} for i in selected]
    meta = {
        "current_parent": {"candidate_id": candidate, "base_fingerprint": "base-fingerprint",
                           "loaded_fingerprint": "base-fingerprint", "overlays": {}, "base_files_modified": False},
        "num_tokens": 1, "stages": stages, "expected_nodes": 29,
        "expected_edges": len(selected), "exact_input_ids": [10],
        "pruning": {"node_threshold": 0.0, "edge_threshold": 0.0},
        "objective": "target_logit_minus_contrast_logit", "score": 1.5,
        "target": {"id": 11, "text": "A"}, "contrast": {"id": 12, "text": "B"},
        "model_path": str(run_dir / "model"), "model_config_sha256": "config",
        "model_weights_sha256": {"model.safetensors": "weights"}, "tokenizer_file_sha256": {},
        "implementation_sha256": "adapter", "source_manifest_sha256": "source",
        "dtype": "float32", "device": "cuda:0", "actual_dtype": "torch.float32",
        "actual_device": "cuda:0", "lrp_rule": "Attn-LRP", "attention_implementation": "eager",
        "granularity": "block", "environment": {"torch": "test"},
    }
    if layers is not None:
        meta["transition_coverage"] = {
            "schema": "debug-xai.transition-coverage.v1", "mode": "selective_lazy",
            "full_model_forward_backward": True, "all_stage_nodes": True,
            "requested_layers": selected, "computed_transitions": pairs,
            "total_transitions": 28, "expected_stored_edges": len(selected),
        }
    transitions = []
    for i, pair in zip(selected, pairs):
        archive = directory / f"transition_{i:03d}.npz"
        np.savez_compressed(archive, matrix=np.array([[0.25]], dtype=np.float32))
        transitions.append({**pair, "file": archive.name, "sha256": sha(archive),
                            "shape": [1, 1], "dtype": "float32"})
    graph = {"schema": "debug-xai.residual-token-dense-graph.v1", "metadata": meta,
             "nodes": [{"id": stage["id"] + ":0", "relevance": 0.25} for stage in stages],
             "transitions": transitions, "statistics": {"nodes": 29, "edges": len(selected),
                                                        "transitions": len(selected)}}
    graph_path = directory / "attribution_graph.json"
    write(graph_path, graph)
    write(directory / "request.json", meta)
    write(directory / "input_attribution.json", {"metadata": meta, "relevance": [0.25]})
    if layers is not None:
        write(directory / "candidate.json", components)
        request = {"candidate_id": candidate, "model": meta["model_path"],
                   "parent_manifest": str(directory / "candidate.json"), "blob_root": str(run_dir / "blobs"),
                   "exact_input_ids": [10], "target_token_id": 11, "contrast_token_id": 12,
                   "dtype": "float32", "device": "cuda:0", "transition_layers": selected}
        write_reconstruction_recipe(directory, request, meta, sys.executable)
    seal(directory)
    return graph_path, graph, candidate


class GraphArtifactAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def audit(self, path, candidate, *, accelerated=True):
        return continuation.validate_graph_artifacts(path, candidate, accelerated,
                                                    expected_sha256=sha(path), run_dir=self.root)

    def test_valid_inherited_full_bundle_audits_all_worker_artifacts(self):
        path, _, candidate = bundle(self.root)
        result = self.audit(path, candidate, accelerated=False)
        self.assertEqual(len(result), 32)  # 28 matrices, 3 JSON artifacts, manifest.
        self.assertEqual(result[str(path.parent / "transition_027.npz")], sha(path.parent / "transition_027.npz"))
        self.assertEqual(result[str(path.parent / "manifest.json")], sha(path.parent / "manifest.json"))

    def test_valid_middle3_bundle_audits_candidate_and_reconstruction_receipts(self):
        path, _, candidate = bundle(self.root, layers=[12, 13, 14])
        result = self.audit(path, candidate)
        self.assertEqual(len(result), 9)
        self.assertIn(str(path.parent / "candidate.json"), result)
        self.assertIn(str(path.parent / "reconstruction.json"), result)

    def test_missing_or_tampered_npz_fails_even_when_graph_json_is_unchanged(self):
        for mode in ("missing", "tampered"):
            with self.subTest(mode=mode):
                path, _, candidate = bundle(self.root / mode, layers=[12, 13, 14])
                archive = path.parent / "transition_013.npz"
                if mode == "missing":
                    archive.unlink()
                else:
                    archive.write_bytes(b"corrupt")
                with self.assertRaises(RuntimeError):
                    self.audit(path, candidate)

    def test_required_recipe_and_candidate_cannot_be_omitted_from_manifest(self):
        for name in ("reconstruction.json", "candidate.json"):
            with self.subTest(name=name):
                path, _, candidate = bundle(self.root / name, layers=[12, 13, 14])
                (path.parent / name).unlink()
                seal(path.parent)
                with self.assertRaisesRegex(RuntimeError, "recipe|candidate|artifact|manifest"):
                    self.audit(path, candidate)

    def test_recipe_identity_and_candidate_map_are_checked_beyond_file_checksums(self):
        for name in ("reconstruction.json", "candidate.json"):
            with self.subTest(name=name):
                path, _, candidate = bundle(self.root / name, layers=[12, 13, 14])
                artifact = path.parent / name
                data = json.loads(artifact.read_text())
                if name == "candidate.json":
                    data["__base_fingerprint__"] = "different-base"
                else:
                    data["request"]["exact_input_ids"] = [99]
                    data["request_sha256"] = digest(data["request"])
                write(artifact, data)
                seal(path.parent)
                with self.assertRaises(RuntimeError):
                    self.audit(path, candidate)

    def test_inherited_and_accelerated_scopes_cannot_be_interchanged(self):
        for layers, accelerated in ((None, True), ([12, 13, 14], False), ([13, 14, 15], True)):
            with self.subTest(layers=layers, accelerated=accelerated):
                path, _, candidate = bundle(self.root / str(layers), layers=layers)
                with self.assertRaises(RuntimeError):
                    self.audit(path, candidate, accelerated=accelerated)

    def test_failed_worker_and_graph_manifest_archive_disagreement_fail_closed(self):
        path, graph, candidate = bundle(self.root, layers=[12, 13, 14])
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["status"] = "failed"
        write(manifest_path, manifest)
        with self.assertRaises(RuntimeError):
            self.audit(path, candidate)
        seal(path.parent)
        graph["transitions"][0]["sha256"] = "0" * 64
        write(path, graph)
        seal(path.parent)
        with self.assertRaisesRegex(RuntimeError, "archive|checksum"):
            self.audit(path, candidate)

    def test_truncated_node_coverage_and_escaping_manifest_path_are_rejected(self):
        path, graph, candidate = bundle(self.root, layers=[12, 13, 14])
        graph["nodes"].pop()
        write(path, graph)
        seal(path.parent)
        with self.assertRaises(RuntimeError):
            self.audit(path, candidate)
        graph["nodes"].append({"id": "L27.post:0", "relevance": 0.25})
        write(path, graph)
        seal(path.parent)
        outside = path.parent.parent / "outside.json"
        write(outside, {"unrelated": True})
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["../outside.json"] = {"sha256": sha(outside)}
        write(manifest_path, manifest)
        with self.assertRaisesRegex(RuntimeError, "escapes|path"):
            self.audit(path, candidate)

    def test_hashing_streams_instead_of_reading_an_artifact_whole(self):
        path = self.root / "large-artifact.bin"
        payload = b"bounded-memory" * 200000
        path.write_bytes(payload)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
            self.assertEqual(continuation.sha(path), hashlib.sha256(payload).hexdigest())

    def test_completion_segment_cannot_accept_graph_json_after_its_archive_is_deleted(self):
        path, _, candidate = bundle(self.root)
        (path.parent / "transition_027.npz").unlink()
        output = self.root / "generation.json"
        write(output, {"generation": {"token_ids": [1, 2]}, "score": {"strict_prompt": False}})
        row = {"case_id": "case", "generated_token_ids_sha256": hashlib.sha256(b"[1, 2]").hexdigest(),
               "strict_prompt": False, "graph_file": str(path), "graph_sha256": sha(path)}
        write(self.root / "lrp_measurements/batch.json", {"iteration": 0, "candidate_id": candidate,
              "operation_id": "operation", "status": "measured", "cases": [row]})
        events = [
            {"event_type": "IterationCompleted", "payload": {"iteration": 0}},
            {"event_type": "BatchSampled", "payload": {"iteration": 0, "case_ids": ["case"]}},
            {"event_type": "EvaluationCompleted", "operation_id": "operation", "payload": {"evaluation": {
                "iteration": 0, "purpose": "train_before", "split": "train", "candidate_id": candidate,
                "observations": [{"case_id": "case", "output": {"uri": output.name, "sha256": "sha256:" + sha(output)}}],
            }}},
        ]
        with self.assertRaises(RuntimeError):
            continuation.audit_segment(self.root, events, [["case"]], completed_count=1)


if __name__ == "__main__":
    unittest.main()
