"""Execute real host methods with synthetic generation and local artifact storage.

AST loading avoids importing the unavailable model stack. Evaluations, policies,
recording, quality diagnostics, full-TRAIN guards, and batch LRP decisions are real.
Only generation/scoring, model checkout, and engine/store boundaries are supplied.
"""

import ast
import asyncio
import importlib.metadata
import json
import sys
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/AutoSaddler/src")]

from autosaddler.v2.core.domain import (
    ArtifactRef, Case, Cost, Evaluation, Observation, PatchVerdict, sha256_digest,
)
from autosaddler.v2.core.policies import (
    BudgetPolicy, CoverageFirstMeanDevelopmentRanking,
    CoverageSafeMatchedValidStrictImprovement, EpochShuffledTaskSelectionPolicy,
    FullOnAcceptDevelopment, PolicyBundle,
)
from lrp_editing.attribution import Attribution
from lrp_editing.config import Config
from lrp_editing.data import Dataset
from lrp_editing.evaluation import Generation, Score, record
from lrp_editing.evolution.batching import PlannedTaskSelectionPolicy
from lrp_editing.evolution.settings import json_text, write_json4
from lrp_editing.io import file_hash
from lrp_editing.prompts import system_prompt
from lrp_editing.quality import preservation_issues, quality_flags


def load_host_methods():
    path = ROOT / "src/lrp_editing/evolution/runtime.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "NoRegressionImprovement", "generation_record", "EditingEvaluator",
        "TrainingEvidence", "object_schema", "EditingPromptPack", "editing_system_prompt",
    }
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    host = next(node for node in tree.body if getattr(node, "name", None) == "EditingHost")
    host.body = [
        node for node in host.body if getattr(node, "name", None) in {"training_guard", "build_engine"}
    ]
    namespace = {
        **globals(), "__file__": str(path), "__package__": "lrp_editing.evolution",
        "__spec__": None,
        "AutoSaddlerEngine": SimpleNamespace, "ScenarioComponents": SimpleNamespace,
        "RunState": SimpleNamespace(replay=empty_run_state),
    }
    exec(compile(ast.Module(body=[*nodes, host], type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def empty_run_state(events):
    if events:
        raise ValueError("The host construction fixture supports only a fresh empty store")
    return SimpleNamespace(candidates={})


RUNTIME = load_host_methods()


class LocalStore:
    def __init__(self, path):
        self.run_dir = path
        self.run_id = "test-run"
        self.saved_events = []

    def initialize(self, **resolved):
        self.resolved = resolved

    def events(self):
        return tuple(self.saved_events)

    def events_of_type(self, event_type):
        return tuple(event for event in self.saved_events if event.event_type == event_type)

    def write_json(self, relative, value, *, kind):
        path = self.run_dir / relative
        write_json4(path, value)
        return ArtifactRef(relative, kind, "sha256:" + file_hash(path))

    def read(self, ref):
        path = self.run_dir / ref.uri
        if "sha256:" + file_hash(path) != ref.sha256:
            raise ValueError("artifact checksum mismatch")
        return json.loads(path.read_text(encoding="utf-8"))


class AttemptSink:
    def __init__(self):
        self.observations = {}

    def completed(self, *, candidate_id, case_id, repetition):
        return self.observations.get((candidate_id, case_id, repetition))

    def start(self, *, candidate_id, case_id, repetition):
        return (candidate_id, case_id, repetition), 1

    def complete(self, attempt_id, observation, cost):
        self.observations[attempt_id] = observation


class DevelopmentAcceptanceRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.train_ids = ["a", "b", "c", "off-batch"]
        dataset_path = self.root / "input.jsonl"
        dataset_path.write_text("".join(json.dumps({
            "key": key, "prompt": key + ": say PASS", "instruction_id_list": ["synthetic:pass"],
            "kwargs": [{}],
        }) + "\n" for key in [*self.train_ids, "dev", "test"]), encoding="utf-8")
        self.generated = []
        self.prefetched = []
        self.attributed = []
        self.checkouts = []
        self.scores = {key: True for key in [*self.train_ids, "dev", "test"]}
        self.responses = {}
        self.host = RUNTIME.EditingHost()
        self.host.store = LocalStore(self.root / "run")
        self.host.dataset = Dataset.load(dataset_path)
        config = Config()
        self.host.config = replace(config, editor=replace(
            config.editor, research_protocol=True, official_checker_only=False,
        ))
        self.host.settings = SimpleNamespace(
            require_development_improvement=True, iterations=1, threads=1,
            online_attribution={"all_cases": True}, training_batch_offset=0,
            training_batches=None, batch_size=3, seed=7, editor_transport="openai",
            session_timeout_seconds=60, session_retries=0, resolved=lambda: {},
        )
        self.host.manifest = {"splits": {
            "train": self.train_ids, "development": ["dev"], "test": ["test"],
        }}
        self.host.fingerprint = "synthetic-official-checker"
        self.host.seed_id = "sha256:seed"
        self.host.weights = SimpleNamespace(base_fingerprint="synthetic-model")
        self.host.space = SimpleNamespace(
            checkout=self.checkouts.append, components=lambda candidate_id: {},
        )
        self.host.read_artifact = self.host.store.read

        def generate(cases):
            self.generated.extend(case.case_id for case in cases)
            return tuple(Generation(
                case.case_id, self.responses.get(case.case_id, "PASS"), "PASS", 1, "stop",
                token_ids=(1,),
            ) for case in cases)

        def attribute(candidate_id, records):
            self.attributed.append([row["case_id"] for row in records])
            artifacts = []
            for row in records:
                path = self.root / (row["case_id"] + "-graph.json")
                write_json4(path, {"candidate_id": candidate_id, "case_id": row["case_id"]})
                artifacts.append(Attribution(
                    row["case_id"], "provided", graph_file=str(path), graph_sha256=file_hash(path),
                ))
            return artifacts

        self.host.backend = SimpleNamespace(
            generate=generate,
            prefetch=lambda cases: self.prefetched.append([case.case_id for case in cases]),
        )
        self.host.evaluator = SimpleNamespace(score=lambda case, response: Score(
            (self.scores[case.case_id],), (self.scores[case.case_id],),
        ))
        self.host.attributions = attribute

    def evaluate(self, ids=("a", "b", "c"), *, split="train", candidate="sha256:seed"):
        purpose = "train_before" if split == "train" else split
        context = SimpleNamespace(
            split=split, purpose=purpose, iteration=None if split == "test" else 0,
            repetitions=1, operation_id="test-run:" + purpose + ":" + candidate,
            artifact_dir=self.host.store.run_dir / "evaluations" / (purpose + candidate[7:]),
            attempt_sink=AttemptSink(),
        )
        cases = tuple(Case(key, split, {}) for key in ids)
        return asyncio.run(RUNTIME.EditingEvaluator(self.host).evaluate(
            SimpleNamespace(candidate_id=candidate), cases, context,
        ))

    def build_engine(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda=None))
        with patch.dict(sys.modules, {"torch": torch}), patch.object(
            importlib.metadata, "version", return_value="synthetic-test-version"
        ):
            return self.host.build_engine(provider=None)

    def lrp_decisions(self):
        return [json.loads(path.read_text()) for path in
                (self.host.store.run_dir / "lrp_measurements").glob("*.json")]

    def test_dev_mode_generates_only_the_mini_batch_and_records_all_passed_lrp_skip(self):
        evaluation = self.evaluate()
        self.assertEqual(self.generated, ["a", "b", "c"])
        self.assertEqual(self.prefetched, [["a", "b", "c"]])
        self.assertFalse((self.host.store.run_dir / "training_guards").exists())
        self.assertEqual(evaluation.aggregate_score, 1.0)
        self.assertTrue(all("training_guard" not in row.metadata for row in evaluation.observations))
        self.assertEqual(self.attributed, [])
        self.assertEqual(self.lrp_decisions()[0]["status"], "skipped_all_passed")

    def test_dev_mode_keeps_fresh_lrp_for_every_mixed_batch_case(self):
        self.scores["b"] = False
        self.evaluate()
        self.assertEqual(self.generated, ["a", "b", "c"])
        self.assertEqual(self.attributed, [["a", "b", "c"]])
        decision = self.lrp_decisions()[0]
        self.assertEqual(decision["status"], "measured")
        self.assertEqual([row["case_id"] for row in decision["cases"]], ["a", "b", "c"])

    def test_legacy_mode_still_evaluates_full_train_guard(self):
        self.host.settings.require_development_improvement = False
        evaluation = self.evaluate()
        self.assertEqual(self.generated, ["a", "b", "c", "off-batch"])
        self.assertTrue(all("training_guard" in row.metadata for row in evaluation.observations))
        self.assertTrue((self.host.store.run_dir / "training_guards/seed.json").exists())

    def test_dev_mode_blocks_direct_full_train_guard_before_prefetch(self):
        with self.assertRaisesRegex(ValueError, "Full-TRAIN evaluation is disabled"):
            self.host.training_guard("sha256:seed")
        self.assertEqual(self.prefetched, [])
        self.assertEqual(self.generated, [])
        self.assertFalse((self.host.store.run_dir / "training_guards").exists())

    def test_real_engine_policy_allows_net_gain_with_regression_and_quality_flags(self):
        engine = self.build_engine()
        self.scores.update(a=True, b=False, c=False)
        parent = self.evaluate()
        self.scores.update(a=False, b=True, c=True)
        self.responses.update(b="", c="repeat " * 100)
        child = self.evaluate(candidate="sha256:child")
        self.assertTrue(any(
            self.host.read_artifact(row.output)["quality_indicators"]["flags"]
            for row in child.observations
        ))
        verdict = engine.policies.acceptance.compare(parent, child)
        self.assertTrue(verdict.accepted, verdict.reason)
        self.assertEqual((verdict.before_score, verdict.after_score), (1 / 3, 2 / 3))
        self.assertIs(getattr(engine.policies, "require_development_improvement", None), True)

    def test_legacy_engine_policy_keeps_per_case_regression_rejection(self):
        self.host.settings.require_development_improvement = False
        engine = self.build_engine()
        self.scores.update(a=True, b=False, c=False)
        parent = self.evaluate()
        self.scores.update(a=False, b=True, c=True)
        child = self.evaluate(candidate="sha256:child")
        verdict = engine.policies.acceptance.compare(parent, child)
        self.assertFalse(verdict.accepted)
        self.assertIn("training cases regressed", verdict.reason)

    def test_phase2_settings_reach_engine_and_optimizer_prompt(self):
        self.host.settings.batch_size = 1
        self.host.settings.editing = replace(self.host.config,
            data=replace(self.host.config.data, edit_case_ids=tuple(self.train_ids)),
            editor=replace(self.host.config.editor, max_cases_per_pass=1))
        self.host.settings.development_max_prompt_regression = 1
        self.host.settings.require_training_protection = True
        self.host.settings.initial_protected_case_ids = ("a",)
        self.host.settings.initial_protection_evaluation_id = "sha256:proof"
        engine = self.build_engine()
        self.assertEqual(engine.policies.development_max_prompt_regression, 1)
        self.assertEqual(engine.initial_protected_case_ids, ("a",))
        self.assertEqual(engine.initial_protection_evaluation_id, "sha256:proof")
        prompt = RUNTIME.editing_system_prompt(self.host.config,
            require_development_improvement=True, require_training_protection=True,
            development_max_prompt_regression=1)
        self.assertIn("current accepted incumbent minus 1", prompt)
        self.assertNotIn("strict DEV improvement", prompt)
        self.assertNotIn("DEV strict must improve", prompt)

    def test_dev_mode_rejects_test_access_before_optimization_completes(self):
        with self.assertRaisesRegex(ValueError, "Test is locked"):
            self.evaluate(ids=("test",), split="test")
        self.assertEqual(self.generated, [])
        self.assertEqual(self.checkouts, [])

    def test_dev_mode_rejects_non_training_cases_in_a_training_request(self):
        with self.assertRaisesRegex(ValueError, "unauthorized split or case"):
            self.evaluate(ids=("a", "dev"))
        self.assertEqual(self.generated, [])
        self.assertEqual(self.checkouts, [])


if __name__ == "__main__":
    unittest.main()
