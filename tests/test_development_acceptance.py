"""Offline behavior tests for the real vendored engine, store and replay.

Run with ``python tests/test_development_acceptance.py``. The optional schema and
YAML adapters only cover fixture serialization when those packages are absent;
all acceptance, evaluation, event persistence and replay code is production code.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from dataclasses import replace
from types import ModuleType
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/AutoSaddler/src"))

if importlib.util.find_spec("jsonschema") is None:
    schema_module = ModuleType("jsonschema")
    schema_module.ValidationError = type("ValidationError", (ValueError,), {})
    validators = ModuleType("jsonschema.validators")

    class EmptySchemaValidator:
        def __init__(self, schema):
            self.check_schema(schema)

        @classmethod
        def check_schema(cls, schema):
            if schema != {}:
                raise AssertionError("Offline fixture adapter supports empty schemas only")

        def validate(self, output):
            pass

    validators.validator_for = lambda schema: EmptySchemaValidator
    sys.modules["jsonschema"] = schema_module
    sys.modules["jsonschema.validators"] = validators

if importlib.util.find_spec("yaml") is None:
    yaml_module = ModuleType("yaml")
    yaml_module.safe_dump = lambda value, **kwargs: json.dumps(value, **kwargs)
    yaml_module.safe_load = json.loads
    sys.modules["yaml"] = yaml_module

from autosaddler.v2.core.domain import ArtifactRef, Case, Cost, Evaluation, Observation, sha256_digest
from autosaddler.v2.core.engine import AutoSaddlerEngine
from autosaddler.v2.core.events import RunEvent
from autosaddler.v2.core.policies import (
    BudgetPolicy, FixedTaskSelectionPolicy, FullOnAcceptDevelopment,
    MatchedValidStrictImprovement, MeanDevelopmentRanking, PolicyBundle,
)
from autosaddler.v2.core.ports import ScenarioComponents
from autosaddler.v2.core.run_state import RunState
from autosaddler.v2.core.serde import record
from autosaddler.v2.harness.component_map import ComponentMapHarnessSpace
from autosaddler.v2.prompting.models import SessionResult, SessionSpec
from autosaddler.v2.storage.local import LocalRunStore


class PromptPack:
    def __init__(self):
        self.contexts = []

    def session(self, kind, context):
        self.contexts.append((kind, context))
        return SessionSpec(kind, "offline test", json.dumps(context), {}, {}, {}, frozenset())


class Provider:
    def __init__(self):
        self.versions = {}

    async def run(self, request):
        context = json.loads(request.spec.task_prompt)
        if request.spec.kind == "evolve":
            # Deliberately retry an old parent to exercise incumbent comparison.
            output = {"parent_ids": [context["candidate_ids"][0]]}
        elif request.spec.kind == "diagnose_patch":
            output = {"updates": {"version": str(self.versions.get(
                context["iteration"], context["iteration"] + 1))}}
        else:
            output = {"lessons": []}
        return SessionResult("completed", output, "offline", (), (), Cost())


class Evaluator:
    def __init__(self, space, store, dev_scores, train_scores, invalid=None):
        self.space, self.store = space, store
        self.dev_scores, self.train_scores = dev_scores, train_scores
        self.invalid = invalid
        self.calls = []

    async def evaluate(self, candidate, cases, context):
        version = int(self.space._load(candidate.candidate_id)["version"])
        self.calls.append((version, context.purpose, tuple(case.case_id for case in cases)))
        if context.purpose == "test":
            assert self.store.events_of_type("OptimizationCompleted")
        scores = self.dev_scores[version] if context.split == "development" else self.train_scores[version]
        requested = tuple(case.case_id for case in cases)
        if context.split == "development" and version and self.invalid == "subset":
            cases = cases[:1]
            requested = requested[:1]
        observations = []
        for index, case in enumerate(cases):
            repetitions = context.repetitions
            if context.split == "development" and version and self.invalid == "repetition":
                repetitions = 1
            for repetition in range(repetitions):
                score = scores[index]
                if context.split == "development" and version and self.invalid == "invalid" and index == 2:
                    score = None
                observations.append(Observation.create(
                    candidate_id=candidate.candidate_id, case_id=case.case_id,
                    split=context.split, repetition=repetition,
                    disposition="invalid" if score is None else "success" if score == 1 else "task_failure",
                    score=score, evaluator_fingerprint="offline",
                ))
        context.artifact_dir.mkdir(parents=True, exist_ok=True)
        return Evaluation(
            sha256_digest(context.operation_id), candidate.candidate_id,
            context.split, context.purpose, context.iteration, requested,
            tuple(observations), ArtifactRef(str(context.artifact_dir.relative_to(self.store.run_dir)), "evaluation-dir"),
        )


class Evidence:
    def __init__(self, store):
        self.store = store

    def build(self, evaluation):
        return self.store.write_json("evidence/current.json", {}, kind="evidence")


class Fixture:
    def __init__(self, root, *, dev_scores=None, train_scores=None, mode=True,
                 iterations=1, repetitions=1, invalid=None, hook=None):
        self.store = LocalRunStore(run_dir=root, run_id="offline", transition_hook=hook)
        self.store.initialize(resolved_config={}, resolved_entities={})
        self.space = ComponentMapHarnessSpace(baseline={"version": "0"}, store_root=root / "candidates")
        self.prompts = PromptPack()
        self.provider = Provider()
        self.evaluator = Evaluator(self.space, self.store,
            dev_scores or [[1, 0, 0], [1, 0, 0]],
            train_scores or [[1, 0, 0], [0, 1, 1], [0, 1, 1]], invalid)
        self.scenario = ScenarioComponents(
            "offline", "1", self.space, self.evaluator, Evidence(self.store), self.prompts,
            tuple(Case(f"train-{i}", "train", {}) for i in range(3)),
            tuple(Case(f"dev-{i}", "development", {}) for i in range(3)), frozenset(),
            test_cases=(Case("test-0", "test", {}),), evaluation_repetitions=repetitions,
        )
        policy = PolicyBundle(FixedTaskSelectionPolicy(batch_size=3), MatchedValidStrictImprovement(),
            FullOnAcceptDevelopment(), MeanDevelopmentRanking(), BudgetPolicy(10000, iterations))
        self.policies = replace(policy, require_development_improvement=mode)

    def run(self):
        return AutoSaddlerEngine(store=self.store, scenario=self.scenario,
            provider=self.provider, policies=self.policies).run()


class DevelopmentAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, **kwargs):
        return Fixture(self.root, **kwargs)

    def test_minibatch_gain_with_dev_tie_is_declined_and_never_enters_parent_pool(self):
        fixture = self.fixture(iterations=2, dev_scores=[[1, 0, 0], [1, 0, 0], [0, 0, 0]])
        result = fixture.run()
        evolutions = fixture.store.events_of_type("EvolutionRecorded")
        self.assertEqual([event.payload["accepted"] for event in evolutions], [False, False])
        seed = fixture.space.seed().candidate_id
        self.assertEqual(RunState.replay(fixture.store.events()).accepted_candidate_ids, (seed,))
        self.assertEqual(result.selected_candidate_id, seed)
        self.assertTrue(all(context["candidate_ids"] == [seed]
                            for kind, context in fixture.prompts.contexts if kind == "evolve"))
        self.assertTrue(all(event.payload["verdict"]["accepted"]
                            for event in fixture.store.events_of_type("AcceptanceDecided")))

    def test_dev_gain_accepts_even_with_individual_minibatch_regression(self):
        fixture = self.fixture(dev_scores=[[1, 0, 0], [1, 1, 0]])
        fixture.run()
        self.assertTrue(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])
        self.assertEqual(len(RunState.replay(fixture.store.events()).accepted_candidate_ids), 2)

    def test_old_parent_gain_must_beat_latest_accepted_checkpoint(self):
        fixture = self.fixture(iterations=2, dev_scores=[[0, 0, 0], [1, 1, 0], [1, 0, 0]])
        fixture.run()
        self.assertEqual([event.payload["accepted"] for event in fixture.store.events_of_type("EvolutionRecorded")],
                         [True, False])

    def test_dev_decline_restores_current_checkpoint_even_for_older_selected_parent(self):
        fixture = self.fixture(iterations=2, dev_scores=[[0, 0, 0], [1, 1, 0], [1, 0, 0]])
        checkouts = []
        fixture.space.checkout = checkouts.append
        fixture.run()
        incumbent = fixture.store.events_of_type("EvolutionRecorded")[0].payload["candidate_id"]
        completed = fixture.store.events_of_type("IterationCompleted")[-1]
        self.assertEqual(completed.payload["resulting_candidate_id"], incumbent)
        self.assertEqual(checkouts[-1], incumbent)

    def test_default_policy_still_accepts_minibatch_gain_with_dev_tie(self):
        fixture = self.fixture(mode=False)
        fixture.run()
        self.assertTrue(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])

    def test_no_minibatch_gain_skips_child_dev(self):
        fixture = self.fixture(train_scores=[[1, 0, 0], [0, 1, 0]])
        fixture.run()
        self.assertFalse(any(version and purpose == "development" for version, purpose, _ in fixture.evaluator.calls))
        self.assertFalse(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])

    def test_all_passed_batch_skips_mutation_and_child_dev(self):
        fixture = self.fixture(train_scores=[[1, 1, 1]])
        fixture.run()
        self.assertFalse(fixture.store.events_of_type("CandidateFinalized"))
        self.assertEqual([kind for kind, _ in fixture.prompts.contexts], ["evolve"])

    def test_incomplete_or_invalid_dev_cannot_accept_a_subset_aggregate(self):
        for invalid in ("subset", "repetition", "invalid"):
            with self.subTest(invalid=invalid):
                fixture = Fixture(self.root / invalid, dev_scores=[[0, 0, 0], [1, 1, 1]],
                                  invalid=invalid, repetitions=2)
                fixture.run()
                self.assertFalse(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])

    def test_replay_rejects_an_accepted_candidate_without_dev_gate_evidence(self):
        fixture = self.fixture(dev_scores=[[0, 0, 0], [1, 0, 0]])
        fixture.run()
        events = tuple(event for event in fixture.store.events()
                       if event.event_type != "DevelopmentAcceptanceDecided")
        with self.assertRaisesRegex(ValueError, "development acceptance"):
            RunState.replay(events)

    def test_resume_cannot_disable_dev_acceptance(self):
        fixture = self.fixture()
        fixture.run()
        fixture.policies = replace(fixture.policies, require_development_improvement=False)
        with self.assertRaisesRegex(ValueError, "acceptance mode"):
            fixture.run()

    def test_crash_resume_keeps_final_acceptance_atomic(self):
        for dev_gain in (False, True):
            for boundary in ("EvaluationCompleted", "DevelopmentAcceptanceDecided", "EvolutionRecorded"):
                with self.subTest(dev_gain=dev_gain, boundary=boundary):
                    def crash(event):
                        if event.event_type == boundary and (
                            boundary != "EvaluationCompleted" or
                            event.operation_id.endswith(":iteration:0:development")
                        ):
                            raise InterruptedError("simulated crash after durable append")

                    fixture = Fixture(self.root / f"{boundary}-{dev_gain}", hook=crash,
                        dev_scores=[[1, 0, 0], [1, int(dev_gain), 0]])
                    with self.assertRaises(InterruptedError):
                        fixture.run()
                    interrupted = RunState.replay(fixture.store.events())
                    expected_count = 2 if boundary == "EvolutionRecorded" and dev_gain else 1
                    self.assertEqual(len(interrupted.accepted_candidate_ids), expected_count)
                    fixture.store.transition_hook = None
                    fixture.run()
                    final_state = RunState.replay(fixture.store.events())
                    self.assertEqual(len(final_state.accepted_candidate_ids), 2 if dev_gain else 1)
                    self.assertEqual(len(fixture.store.events_of_type("DevelopmentAcceptanceDecided")), 1)
                    self.assertEqual(len(fixture.store.events_of_type("EvolutionRecorded")), 1)
                    self.assertEqual(sum(version == 1 and purpose == "development"
                        for version, purpose, _ in fixture.evaluator.calls), 1)

    def test_replay_recomputes_gate_from_dev_evidence(self):
        fixture = self.fixture(dev_scores=[[1, 0, 0], [1, 0, 0]])
        fixture.run()
        events = []
        for event in fixture.store.events():
            if event.event_type == "DevelopmentAcceptanceDecided":
                payload = dict(event.payload)
                payload["verdict"] = {**payload["verdict"], "accepted": True}
                event = replace(event, payload=payload)
            events.append(event)
        with self.assertRaisesRegex(ValueError, "development acceptance verdict"):
            RunState.replay(tuple(events))

    def test_declined_duplicate_cannot_overwrite_incumbent_dev_receipt(self):
        fixture = self.fixture(iterations=2, dev_scores=[[0, 0, 0], [1, 1, 0]])
        fixture.provider.versions[1] = 1

        def perturb_later_evaluation(event):
            if event.event_type == "IterationCompleted" and event.payload["iteration"] == 0:
                fixture.evaluator.dev_scores[1] = [1, 0, 0]

        fixture.store.transition_hook = perturb_later_evaluation
        result = fixture.run()
        gates = fixture.store.events_of_type("DevelopmentAcceptanceDecided")
        self.assertEqual(gates[-1].payload["verdict"]["before_score"], 2 / 3)
        self.assertFalse(gates[-1].payload["verdict"]["accepted"])
        self.assertEqual(result.development_score, 2 / 3)


if __name__ == "__main__":
    unittest.main()
