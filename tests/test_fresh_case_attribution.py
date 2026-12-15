"""Dependency-light orchestration checks; run directly with Python's unittest.

The graph worker's numerical checks remain in the existing torch-backed suite.
Only external/model dependencies are stubbed here; production orchestration and
artifact validation are loaded unchanged from the adjacent source tree.
"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from contextlib import ContextDecorator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch


@dataclass(frozen=True)
class Artifact:
    case_id: str
    status: str
    reason: str = ""
    graph: dict | None = None
    graph_file: str | None = None
    graph_sha256: str | None = None


class Inference(ContextDecorator):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def modules():
    prefix = "_fresh_case_test"
    source = Path(__file__).resolve().parents[1] / "src/lrp_editing/evolution"
    dependencies = {
        prefix: types.ModuleType(prefix),
        prefix + ".evolution": types.ModuleType(prefix + ".evolution"),
        prefix + ".attribution": types.SimpleNamespace(Attribution=Artifact),
        prefix + ".io": types.SimpleNamespace(file_hash=sha, append_jsonl=lambda *a, **k: None),
        prefix + ".evolution.settings": types.SimpleNamespace(write_json4=write),
        "torch": types.SimpleNamespace(inference_mode=Inference, tensor=lambda x, **k: x),
    }
    result = []
    with patch.dict(sys.modules, dependencies):
        for name in ("online", "edited_attribution"):
            spec = importlib.util.spec_from_file_location(prefix + ".evolution." + name, source / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            result.append(module)
    return result


class FreshCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.online_module, cls.edited_module = modules()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = types.SimpleNamespace(case_id="case", fingerprint="case-fingerprint", to_dict=lambda: {"key": "case"})
        self.row = {
            "case_id": "case", "case_fingerprint": "case-fingerprint",
            "attribution_measurement_id": "session-a",
            "generation": {"token_ids": [1, 2], "raw_response": "ok", "finish_reason": "eos"},
            "score": {"strict_prompt": True},
        }
        self.online = object.__new__(self.online_module.OnlineAttribution)
        self.online.root = self.root
        self.online.config = {"all_cases": True, "fresh_edited_objectives": True, "max_tokens": 30, "device": "cpu", "chunk_size": 2}
        self.online.implementation = "source"
        self.online.event = lambda *a, **k: None
        self.online.host = types.SimpleNamespace(
            dataset=types.SimpleNamespace(select=lambda ids: [self.case]),
            manifest={"splits": {"train": ["case"]}},
            weights=types.SimpleNamespace(base_fingerprint="base"),
            space=types.SimpleNamespace(capture=lambda: {}, components=lambda identity: {}, store_root=self.root, blob_root=self.root, absorb_session_originals=lambda _: None),
            settings=types.SimpleNamespace(threads=1),
            config=types.SimpleNamespace(model=types.SimpleNamespace(name_or_path="tiny", dtype="float32")),
        )

    def test_prepare_attributes_passing_cases_and_rejects_missing_graph(self):
        seen = []
        self.online.analyze = lambda parent, row: seen.append(row["case_id"]) or Artifact("case", "provided", graph_file="graph", graph_sha256="sha")
        result = self.online.prepare("parent", [self.row])
        self.assertEqual(seen, ["case"])
        self.assertEqual(result[0].status, "provided")
        self.online.analyze = lambda *args: Artifact("case", "not_required")
        with self.assertRaisesRegex(ValueError, "graph"):
            self.online.prepare("parent", [self.row])

    def test_new_mode_requires_measurement_identity(self):
        row = dict(self.row)
        del row["attribution_measurement_id"]
        with self.assertRaisesRegex(ValueError, "measurement"):
            self.online.key("parent", row)
        baseline = self.online.key("parent", self.row)
        self.assertNotEqual(baseline, self.online.key("parent", {**self.row, "attribution_measurement_id": "session-b"}))
        self.assertNotEqual(baseline, self.online.key("other", self.row))

    def test_copilot_config_needs_no_transport_module(self):
        config = {**self.online.config, "vote_provider": "copilot_sdk", "timeout_seconds": 90}
        self.assertEqual(self.online_module.validate_online(config), config)
        with self.assertRaisesRegex(ValueError, "vote_provider"):
            self.online_module.validate_online({**config, "vote_provider": "cloudgpt"})
        with self.assertRaisesRegex(ValueError, "requires all_cases"):
            self.online_module.validate_online({**config, "all_cases": False})

    def test_online_config_uses_copilot_by_default(self):
        config = {**self.online.config, "timeout_seconds": 90}
        self.assertEqual(self.online_module.validate_online(config), config)

    def test_removed_routing_parameters_are_rejected(self):
        config = {**self.online.config, "timeout_seconds": 90}
        for extra in ({"cloudgpt_module": __file__}, {"objective_selector": "rules_only_v1"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Invalid online_attribution"):
                self.online_module.validate_online({**config, **extra})

    def test_current_source_identity_needs_only_mainline_assets(self):
        backend = self.root / "external/debug_xai"
        backend.mkdir(parents=True)
        (backend / "adapter.py").write_text("# attribution backend", encoding="utf-8")
        self.online.host.settings.online_attribution = self.online.config
        self.online.host.store = types.SimpleNamespace(run_dir=self.root)
        with patch.object(self.online_module, "ROOT", self.root):
            instance = self.online_module.OnlineAttribution(self.online.host)
        self.assertEqual(len(instance.implementation), 64)

    def test_copilot_single_localizer_is_audited_without_claiming_consensus(self):
        calls = []

        def vote(stage, prompt, payload, response_key, valid_choice):
            calls.append(payload)
            return {"stage": stage, "valid_votes": 1, "winner": 0,
                    "consensus": False, "selection_rule": "single_astra_localizer"}

        self.online.config["vote_provider"] = "copilot_sdk"
        self.online.client = types.SimpleNamespace(vote=vote)
        audit = self.online.vote(self.root, "error_vote", "prompt", {"ids": [1]}, "token_index", lambda i: i == 0)
        self.assertFalse(audit["consensus"])
        self.assertEqual(audit["valid_votes"], 1)
        self.assertEqual(audit["provider"], "copilot_sdk")
        self.online.vote(self.root, "error_vote", "prompt", {"ids": [1]}, "token_index", lambda i: i == 0)
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(ValueError, "vote audit"):
            self.online.vote(self.root, "error_vote", "prompt", {"ids": [2]}, "token_index", lambda i: i == 0)

    def test_changed_weights_need_fresh_and_matched_graph_for_passing_output(self):
        anchor_path = self.root / "parent.json"
        write(anchor_path, {})
        anchor = Artifact("case", "provided", graph={"measurement_id": "session-a"}, graph_file=str(anchor_path), graph_sha256=sha(anchor_path))
        editor = self.edited_module.EditedAttribution(self.online, types.SimpleNamespace(revision=1), "parent", [anchor])
        requests = []
        fresh_path = self.root / "fresh.json"
        matched_path = self.root / "matched.json"
        write(fresh_path, {})
        write(matched_path, {})
        fresh = Artifact("case", "provided", graph_file=str(fresh_path), graph_sha256=sha(fresh_path))
        matched = Artifact("case", "provided", graph={"parent_score": 1, "edited_score": 2, "target_id": 2, "contrast_id": None}, graph_file=str(matched_path), graph_sha256=sha(matched_path))
        editor._matched = lambda *args: requests.append("matched") or matched
        self.online.verify_graph = lambda *args: {}
        self.online.analyze = lambda identity, row, **kwargs: requests.append(("fresh", row["generation"]["token_ids"])) or fresh
        details, files = editor.refresh([self.row])
        self.assertIn("matched", requests)
        self.assertIn(("fresh", [1, 2]), requests)
        self.assertEqual(files["case"][0], fresh_path)
        self.assertEqual(details["case"]["parent_score"], 1)
        self.assertEqual(details["case"]["matched_parent_objective"]["graph_sha256"], matched.graph_sha256)
        editor.require_measured({})
        fresh_path.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            editor.require_measured({})
        incomplete = self.edited_module.EditedAttribution(self.online, types.SimpleNamespace(revision=1), "parent", [anchor])
        incomplete._matched = lambda *args: matched
        self.online.analyze = lambda *args, **kwargs: Artifact("case", "missing")
        with self.assertRaisesRegex(ValueError, "graphs are both required"):
            incomplete.refresh([self.row])
        self.assertEqual(incomplete.measured, {})
        with self.assertRaisesRegex(ValueError, "every case"):
            incomplete.require_measured({})

    def test_missing_parent_graph_fails_closed_before_measurement(self):
        with self.assertRaisesRegex(ValueError, "graph"):
            self.edited_module.EditedAttribution(self.online, types.SimpleNamespace(revision=1), "parent", [Artifact("case", "not_required")])

    def extension_anchor(self, case_id, parent="parent"):
        path = self.root / case_id / "attribution_graph.json"
        write(path, {"metadata": {"current_parent": {"candidate_id": parent}}})
        return Artifact(case_id, "provided", graph={"measurement_id": case_id},
                        graph_file=str(path), graph_sha256=sha(path))

    def test_extend_anchors_retains_parent_and_requires_new_case_measurement(self):
        first = self.extension_anchor("case")
        editor = self.edited_module.EditedAttribution(
            self.online, types.SimpleNamespace(revision=1), "parent", [first])
        self.online.host.manifest["splits"]["train"].append("new-case")
        verified = []
        self.online.verify_graph = lambda directory, parent: verified.append(parent)
        editor.measured["sha256:" + self.online_module.digest({})] = {"case"}
        editor.measurement_sequence = 7
        editor._pending_measurement = {"evidence": "old"}
        old_scope = editor.measurement_scope
        editor.extend_anchors([self.extension_anchor("new-case")])
        self.assertEqual(set(editor.anchors), {"case", "new-case"})
        self.assertEqual(editor.parent_id, "parent")
        self.assertEqual(editor.measurement_sequence, 7)
        self.assertIsNone(editor._pending_measurement)
        self.assertNotEqual(editor.measurement_scope, old_scope)
        self.assertEqual(verified, ["parent"])
        with self.assertRaisesRegex(ValueError, "every case"):
            editor.require_measured({})

    def test_extend_anchors_rejects_nontraining_and_wrong_parent_without_partial_addition(self):
        first = self.extension_anchor("case")
        editor = self.edited_module.EditedAttribution(
            self.online, types.SimpleNamespace(revision=1), "parent", [first])
        self.online.verify_graph = lambda *args: None
        with self.assertRaisesRegex(ValueError, "training"):
            editor.extend_anchors([self.extension_anchor("holdout")])
        self.online.host.manifest["splits"]["train"].extend(["new-case", "other-case"])
        with self.assertRaisesRegex(ValueError, "parent"):
            editor.extend_anchors([self.extension_anchor("new-case"),
                                   self.extension_anchor("other-case", "current-trial")])
        self.assertEqual(set(editor.anchors), {"case"})

    def test_refresh_credits_attribution_overhead_on_success_and_failure(self):
        self.online.config["fresh_edited_objectives"] = False
        credited, events = [], []
        self.online.event = lambda event, **values: events.append((event, values))
        editor = self.edited_module.EditedAttribution(
            self.online, types.SimpleNamespace(revision=1), "parent", [],
            credit_overhead=credited.append,
        )
        expected = ({"case": {"mode": "measured"}}, {"case": (self.root / "graph", "sha")})
        rows = [self.row]
        editor._refresh = lambda actual: expected if actual is rows else self.fail("Rows changed")
        with patch.object(self.edited_module.time, "monotonic", side_effect=[10.0, 13.5]):
            self.assertIs(editor.refresh(rows), expected)
        self.assertEqual(credited, [3.5])
        self.assertEqual(events[-1][0], "attribution_overhead")
        self.assertFalse(events[-1][1]["failed"])

        def fail(actual):
            raise ValueError("worker failed")

        editor._refresh = fail
        with patch.object(self.edited_module.time, "monotonic", side_effect=[20.0, 27.0]):
            with self.assertRaisesRegex(ValueError, "worker failed"):
                editor.refresh(rows)
        self.assertEqual(credited, [3.5, 7.0])
        self.assertTrue(events[-1][1]["failed"])

    def test_successive_refreshes_get_fresh_current_and_matched_objectives(self):
        target = {"id": 2, "text": "<eos>"}
        parent_meta = {"current_parent": {"candidate_id": "parent"},
                       "target": target, "contrast": None, "exact_input_ids": [10, 1],
                       "score": 7.0, "prompt": "P", "error_prefix": "ok"}
        anchor_path = self.root / "parent" / "attribution_graph.json"
        write(anchor_path, {"metadata": parent_meta})
        anchor = Artifact("case", "provided", graph={"measurement_id": "session-a"},
                          graph_file=str(anchor_path), graph_sha256=sha(anchor_path))

        class Logits:
            def __getitem__(self, item):
                return self if isinstance(item, tuple) else 7.0

            def float(self):
                return self

        class Model:
            device = "cpu"

            def __call__(self, **kwargs):
                return types.SimpleNamespace(logits=Logits())

        self.online.host.backend = types.SimpleNamespace(model=Model())
        self.online.verify_graph = lambda directory, parent: json.loads((directory / "attribution_graph.json").read_text())
        matched_keys, fresh_measurements = [], []

        def run_graph(directory, request, expected):
            matched_keys.append(directory.name)
            graph_dir = directory / "graph_attempt_001"
            graph = {"metadata": {**parent_meta, "current_parent": {"candidate_id": request["candidate_id"]}}}
            write(graph_dir / "attribution_graph.json", graph)
            return graph_dir, graph

        def analyze(identity, row, **kwargs):
            fresh_measurements.append(row["attribution_measurement_id"])
            path = self.root / (str(len(fresh_measurements)) + ".json")
            write(path, {"measurement": fresh_measurements[-1]})
            return Artifact("case", "provided", graph_file=str(path), graph_sha256=sha(path))

        self.online.run_graph, self.online.analyze = run_graph, analyze
        editor = self.edited_module.EditedAttribution(
            self.online, types.SimpleNamespace(revision=1), "parent", [anchor],
            measurement_namespace="attempt-a",
        )
        editor.refresh([self.row])
        editor.refresh([self.row])
        self.assertEqual(len(set(fresh_measurements)), 2)
        self.assertEqual(len(set(matched_keys)), 2)
        interrupted = []

        def fail_fresh(identity, row, **kwargs):
            interrupted.append(row["attribution_measurement_id"])
            raise RuntimeError("localizer interrupted")

        self.online.analyze = fail_fresh
        with self.assertRaisesRegex(RuntimeError, "localizer interrupted"):
            editor.refresh([self.row])
        self.assertEqual(len(matched_keys), 3)
        self.online.analyze = analyze
        editor.refresh([self.row])
        self.assertEqual(fresh_measurements[-1], interrupted[-1])
        self.assertEqual(len(matched_keys), 3, "Exact interrupted measurement should resume its verified matched graph")

    def test_graph_manifest_must_cover_graph_and_every_archive(self):
        graph_dir = self.root / "graph"
        graph_dir.mkdir()
        write(graph_dir / "manifest.json", {"status": "complete", "files": {}})
        write(graph_dir / "attribution_graph.json", {
            "schema": "debug-xai.residual-token-dense-graph.v1", "statistics": {"nodes": 2, "edges": 1},
            "metadata": {"current_parent": {"candidate_id": "parent"}, "expected_nodes": 2, "expected_edges": 1, "stages": ["embedding", "L0.post"], "num_tokens": 1, "pruning": {"node_threshold": 0, "edge_threshold": 0}},
            "nodes": [{"id": "embedding:0"}, {"id": "L0.post:0"}],
            "transitions": [{"file": "edges.npz", "sha256": "absent"}],
        })
        with self.assertRaisesRegex(ValueError, "manifest|archive|checksum"):
            self.online.verify_graph(graph_dir, "parent")

    def test_passing_anchor_is_actual_terminal_token_without_a_failure_vote(self):
        vocabulary = {10: "P", 1: "ok", 2: "<eos>"}

        class Logits:
            def __getitem__(self, item):
                return self if isinstance(item, tuple) else 7.0

            def float(self):
                return self

        class Model:
            device = "cpu"
            generation_config = types.SimpleNamespace(eos_token_id=2)

            def __call__(self, **kwargs):
                return types.SimpleNamespace(logits=Logits())

        self.online.host.backend = types.SimpleNamespace(
            model=Model(), _prompt_text=lambda case: "P",
            tokenizer=types.SimpleNamespace(
                decode=lambda ids, skip_special_tokens=False, **kwargs: "".join(vocabulary[i] for i in ids if not (skip_special_tokens and i == 2)),
                encode=lambda prompt, **kwargs: [10], eos_token_id=2,
            ),
        )
        self.online.vote = lambda *args: self.fail("Passing preservation anchor must not invent a failure vote")
        calls = []

        def run_graph(directory, request, expected):
            calls.append(request)
            graph_dir = directory / "graph_attempt_001"
            graph = {
                "schema": "debug-xai.residual-token-dense-graph.v1", "statistics": {"nodes": 4, "edges": 4},
                "metadata": {"current_parent": {"candidate_id": "parent"}, "exact_input_ids": request["exact_input_ids"],
                             "target": {"id": request["target_token_id"], "text": "<eos>"}, "contrast": None, "score": expected},
            }
            write(graph_dir / "attribution_graph.json", graph)
            return graph_dir, graph

        self.online.run_graph = run_graph
        self.online.verify_graph = lambda directory, parent: json.loads((directory / "attribution_graph.json").read_text())
        artifact = self.online.analyze("parent", self.row)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["target_token_id"], 2)
        self.assertIsNone(calls[0]["contrast_token_id"])
        self.assertEqual(calls[0]["exact_input_ids"], [10, 1])
        self.assertEqual(artifact.graph["objective_kind"], "preservation_anchor")
        self.assertNotIn("error_vote", artifact.graph)
        cached = self.online.analyze("parent", self.row)
        self.assertEqual(cached.graph_sha256, artifact.graph_sha256)
        self.assertEqual(len(calls), 1)
        graph_path = Path(artifact.graph_file)
        graph = json.loads(graph_path.read_text())
        graph["metadata"]["target"]["id"] = 1
        write(graph_path, graph)
        with self.assertRaisesRegex(ValueError, "identity|checksum|objective"):
            self.online.analyze("parent", self.row)
        # A length-limited passing answer still uses its actual last token, not a
        # fabricated EOS or a fabricated failing token.
        self.row["generation"] = {"token_ids": [1], "raw_response": "ok", "finish_reason": "length"}
        terminal = self.online.analyze("parent", self.row)
        self.assertEqual(calls[-1]["target_token_id"], 1)
        self.assertEqual(calls[-1]["exact_input_ids"], [10])
        self.assertEqual(terminal.graph["preservation_anchor"]["kind"], "actual_terminal_token")


if __name__ == "__main__":
    unittest.main()
