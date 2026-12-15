"""Offline transaction tests using the real engine, journal and replay."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from test_development_acceptance import (
    ArtifactRef, Evaluation, Fixture, FixedTaskSelectionPolicy, Observation,
    PolicyBundle, RunState, sha256_digest,
)
from autosaddler.v2.prompting.models import SessionResult
from autosaddler.v2.core.domain import Cost, canonical_json
from autosaddler.v2.harness.component_map import ComponentMapHarnessSpace


class ProtectionEvaluator:
    def __init__(self, fixture, train_scores, dev_scores, invalid=None):
        self.fixture = fixture
        self.train_scores, self.dev_scores = train_scores, dev_scores
        self.invalid = invalid
        self.calls = []
        self.fingerprints = {}
        self.spoof_fingerprint = False
        self.error_at = None

    async def evaluate(self, candidate, cases, context):
        checkout = getattr(self.fixture.space, "checkout", None)
        if callable(checkout):
            checkout(candidate.candidate_id)
        if self.error_at == (context.iteration, context.purpose):
            raise RuntimeError("official generation failed")
        version = int(self.fixture.space._load(candidate.candidate_id)["version"])
        self.calls.append((version, context.purpose, tuple(case.case_id for case in cases)))
        scores = self.dev_scores[version] if context.split == "development" else self.train_scores[version]
        fingerprint = self.fingerprints.get((version, context.purpose), "offline")
        candidate_id = candidate.candidate_id
        if context.purpose == "train_protection":
            if self.invalid == "subset" and len(cases) > 1:
                cases = cases[-1:]
            if self.invalid == "candidate":
                candidate_id = self.fixture.space.seed().candidate_id
        requested = tuple(case.case_id for case in cases)
        observations = []
        for case in cases:
            repetitions = context.repetitions
            if context.purpose == "train_protection" and self.invalid == "repetition":
                repetitions = 1
            score = scores[int(case.case_id.rsplit("-", 1)[1])]
            if context.purpose == "train_protection" and self.invalid == "invalid":
                score = None
            for repetition in range(repetitions):
                observations.append(Observation.create(
                    candidate_id=candidate_id, case_id=case.case_id, split=context.split,
                    repetition=repetition,
                    disposition="invalid" if score is None else "success" if score == 1 else "task_failure",
                    score=score, evaluator_fingerprint=fingerprint,
                    metadata={"evaluator": "spoofed" if self.spoof_fingerprint else fingerprint},
                ))
        context.artifact_dir.mkdir(parents=True, exist_ok=True)
        return Evaluation(
            sha256_digest(context.operation_id), candidate_id, context.split,
            context.purpose, context.iteration, requested, tuple(observations),
            ArtifactRef(str(context.artifact_dir.relative_to(self.fixture.store.run_dir)), "evaluation-dir"),
        )


class TrainingProtectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, name="run", *, train=None, dev=None, iterations=1, invalid=None,
                repetitions=1, hook=None):
        self.assertIn("require_training_protection", PolicyBundle.__dataclass_fields__,
                      "The engine must expose the training-protection policy")
        fixture = Fixture(self.root / name, iterations=iterations, repetitions=repetitions, hook=hook)
        fixture.policies = replace(fixture.policies,
            task_selection=FixedTaskSelectionPolicy(batch_size=1), require_training_protection=True)
        fixture.evaluator = ProtectionEvaluator(fixture,
            train or [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
            dev or [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], invalid)
        fixture.scenario = replace(fixture.scenario, evaluator=fixture.evaluator, test_cases=())
        return fixture

    def test_only_committed_successes_enter_the_next_frozen_protected_set(self):
        fixture = self.fixture(iterations=3,
            train=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1]])
        fixture.run()
        frozen = fixture.store.events_of_type("TrainingProtectionFrozen")
        self.assertEqual([list(event.payload["protected_case_ids"]) for event in frozen],
                         [[], ["train-0"], ["train-0"]])
        self.assertEqual([event.payload["accepted"] for event in fixture.store.events_of_type("EvolutionRecorded")],
                         [True, False, True])
        state = RunState.replay(fixture.store.events())
        self.assertEqual(state.protected_case_ids, ("train-0", "train-2"))
        self.assertEqual(len(state.accepted_candidate_ids), 3)
        self.assertFalse(any(version == 2 and purpose == "development"
                             for version, purpose, _ in fixture.evaluator.calls))
        self.assertIn((3, "train_protection", ("train-0", "train-2")), fixture.evaluator.calls)

    def test_old_dag_parent_does_not_replace_the_frozen_incumbent_or_protection(self):
        fixture = self.fixture(iterations=2)
        checkouts = []
        fixture.space.checkout = checkouts.append
        fixture.run()
        frozen = fixture.store.events_of_type("TrainingProtectionFrozen")
        first_child = fixture.store.events_of_type("EvolutionRecorded")[0].payload["candidate_id"]
        self.assertEqual(frozen[1].payload["incumbent_candidate_id"], first_child)
        self.assertEqual(frozen[1].payload["working_parent_candidate_id"], fixture.space.seed().candidate_id)
        contexts = [context["repair_transaction"] for kind, context in fixture.prompts.contexts
                    if kind == "diagnose_patch"]
        self.assertEqual(contexts, [dict(event.payload) for event in frozen])
        self.assertEqual(checkouts[-1], RunState.replay(fixture.store.events()).current_accepted_candidate_id)

    def test_dev_tie_and_protection_failure_do_not_expand_protection(self):
        for rejected_by in ("development", "protection"):
            with self.subTest(rejected_by=rejected_by):
                fixture = self.fixture(rejected_by, iterations=2,
                    train=[[0, 0, 0], [1, 0, 0], [int(rejected_by != "protection"), 1, 0]],
                    dev=[[0, 0, 0], [1, 0, 0], [1, int(rejected_by != "development"), 0]])
                checkouts = []
                fixture.space.checkout = checkouts.append
                fixture.run()
                state = RunState.replay(fixture.store.events())
                self.assertEqual(state.protected_case_ids, ("train-0",))
                self.assertEqual(len(state.accepted_candidate_ids), 2)
                self.assertEqual(checkouts[-1], state.accepted_candidate_ids[1])

    def test_incomplete_invalid_or_wrong_candidate_guard_cannot_admit(self):
        for invalid in ("subset", "repetition", "invalid", "candidate"):
            with self.subTest(invalid=invalid):
                fixture = self.fixture(invalid, iterations=2, invalid=invalid, repetitions=2)
                fixture.run()
                expected_accepted = 2 if invalid == "subset" else 1
                self.assertEqual(len(RunState.replay(fixture.store.events()).accepted_candidate_ids), expected_accepted)
                self.assertFalse(any(version == 2 and purpose == "development"
                                     for version, purpose, _ in fixture.evaluator.calls))

    def test_crash_resume_preserves_single_commit_and_frozen_context(self):
        for boundary in ("TrainingProtectionFrozen", "EvaluationCompleted", "TrainingProtectionDecided",
                         "DevelopmentAcceptanceDecided", "EvolutionRecorded"):
            with self.subTest(boundary=boundary):
                def crash(event):
                    if event.event_type == boundary and (
                        boundary != "EvaluationCompleted" or
                        event.payload["evaluation"]["purpose"] == "train_protection"
                    ):
                        raise InterruptedError("after durable append")
                fixture = self.fixture(boundary, hook=crash)
                with self.assertRaises(InterruptedError):
                    fixture.run()
                interrupted = RunState.replay(fixture.store.events())
                self.assertEqual(interrupted.protected_case_ids,
                                 ("train-0",) if boundary == "EvolutionRecorded" else ())
                fixture.store.transition_hook = None
                fixture.run()
                state = RunState.replay(fixture.store.events())
                self.assertEqual(state.protected_case_ids, ("train-0",))
                self.assertEqual(len(state.accepted_candidate_ids), 2)
                for event_type in ("TrainingProtectionFrozen", "TrainingProtectionDecided", "EvolutionRecorded"):
                    self.assertEqual(len(fixture.store.events_of_type(event_type)), 1)
                self.assertEqual(sum(purpose == "train_protection" for _, purpose, _ in fixture.evaluator.calls), 1)

    def test_replay_rejects_missing_or_forged_guard_decisions(self):
        fixture = self.fixture()
        fixture.run()
        events = fixture.store.events()
        for tamper in ("missing", "wrong_candidate", "wrong_incumbent", "wrong_evaluation", "shrink_frozen"):
            with self.subTest(tamper=tamper):
                altered = []
                for event in events:
                    if event.event_type == "TrainingProtectionDecided":
                        if tamper == "missing":
                            continue
                        payload = dict(event.payload)
                        if tamper == "wrong_candidate":
                            payload["candidate_id"] = fixture.space.seed().candidate_id
                        elif tamper == "wrong_incumbent":
                            payload["incumbent_candidate_id"] = payload["candidate_id"]
                        elif tamper == "wrong_evaluation":
                            payload["evaluation_id"] = "missing"
                        event = replace(event, payload=payload)
                    elif event.event_type == "TrainingProtectionFrozen" and tamper == "shrink_frozen":
                        event = replace(event, payload={**event.payload, "target_case_ids": []})
                    altered.append(event)
                with self.assertRaises(ValueError):
                    RunState.replay(tuple(altered))

    def test_replay_recomputes_failing_protection_instead_of_trusting_accepted_boolean(self):
        fixture = self.fixture(iterations=2, train=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        fixture.run()
        events = tuple(replace(event, payload={**event.payload, "accepted": True})
                       if event.event_type == "TrainingProtectionDecided" and event.payload["iteration"] == 1
                       else event for event in fixture.store.events())
        with self.assertRaisesRegex(ValueError, "protection.*(verdict|decision)"):
            RunState.replay(events)

    def test_resume_cannot_disable_training_protection(self):
        fixture = self.fixture()
        fixture.run()
        fixture.policies = replace(fixture.policies, require_training_protection=False)
        with self.assertRaisesRegex(ValueError, "protection.*mode"):
            fixture.run()

    def test_noop_search_exhaustion_finishes_iteration_without_polluting_the_pool(self):
        fixture = self.fixture(iterations=2)
        original_run = fixture.provider.run

        async def exhausted(request):
            if request.spec.kind == "diagnose_patch" and json.loads(request.spec.task_prompt)["iteration"] == 1:
                return SessionResult("completed", {"updates": {}}, "repair budget exhausted", (), (), Cost())
            return await original_run(request)

        fixture.provider.run = exhausted
        fixture.run()
        state = RunState.replay(fixture.store.events())
        self.assertEqual(len(state.accepted_candidate_ids), 2)
        self.assertEqual(state.protected_case_ids, ("train-0",))
        completed = fixture.store.events_of_type("IterationCompleted")
        self.assertEqual(len(completed), 2)
        self.assertEqual(completed[-1].payload["outcome"], "mutation_rejected")
        self.assertEqual(completed[-1].payload["resulting_candidate_id"], state.current_accepted_candidate_id)
        self.assertFalse(any(version == 2 for version, _, _ in fixture.evaluator.calls))

    def test_evaluator_fingerprint_cannot_change_across_acceptance_steps(self):
        for purpose in ("train_before", "train_after", "train_protection", "development"):
            with self.subTest(purpose=purpose):
                fixture = self.fixture(purpose)
                fixture.evaluator.fingerprints[(0 if purpose == "train_before" else 1, purpose)] = "different-protocol"
                with self.assertRaisesRegex(ValueError, "evaluator fingerprint"):
                    fixture.run()
                self.assertFalse(fixture.store.events_of_type("EvolutionRecorded"))

    def test_evaluator_metadata_cannot_claim_a_different_observation_identity(self):
        fixture = self.fixture()
        fixture.evaluator.spoof_fingerprint = True
        with self.assertRaisesRegex(ValueError, "evaluator fingerprint"):
            fixture.run()

    def test_protection_requires_single_target_and_development_gate(self):
        fixture = self.fixture()
        with self.assertRaisesRegex(ValueError, "requires development"):
            replace(fixture.policies, require_development_improvement=False)
        fixture.policies = replace(fixture.policies, task_selection=FixedTaskSelectionPolicy(batch_size=3))
        with self.assertRaisesRegex(ValueError, "one new target"):
            fixture.run()

    def test_skipped_cases_are_not_silently_added_to_protection(self):
        fixture = self.fixture(iterations=2, train=[[1, 0, 0], [1, 0, 0], [1, 1, 0]])
        fixture.run()
        self.assertEqual(RunState.replay(fixture.store.events()).protected_case_ids, ("train-1",))
        self.assertEqual(fixture.store.events_of_type("TrainingProtectionFrozen")[1].payload["protected_case_ids"], [])

    def test_outer_evaluation_failure_restores_committed_incumbent(self):
        fixture = self.fixture(iterations=2)
        checkouts = []
        fixture.space.checkout = checkouts.append
        fixture.evaluator.error_at = (1, "train_before")
        with self.assertRaisesRegex(RuntimeError, "official generation failed"):
            fixture.run()
        state = RunState.replay(fixture.store.events())
        self.assertEqual(len(state.accepted_candidate_ids), 2)
        self.assertEqual(checkouts[-1], state.current_accepted_candidate_id)

    def test_completed_run_resume_restores_incumbent_without_new_evaluations(self):
        fixture = self.fixture()
        fixture.run()
        checkouts = []
        fixture.space.checkout = checkouts.append
        evaluations_before = len(fixture.evaluator.calls)
        fixture.run()
        self.assertTrue(checkouts)
        self.assertEqual(set(checkouts), {RunState.replay(fixture.store.events()).current_accepted_candidate_id})
        self.assertEqual(len(fixture.evaluator.calls), evaluations_before)

    def test_replay_rejects_consistently_rehashed_but_different_guard_evaluator(self):
        fixture = self.fixture()
        fixture.run()
        events = []
        for event in fixture.store.events():
            if event.event_type == "EvaluationCompleted" and event.payload["evaluation"]["purpose"] == "train_protection":
                payload = json.loads(json.dumps(dict(event.payload)))
                for row in payload["evaluation"]["observations"]:
                    row["metadata"]["evaluator"] = "different-protocol"
                    row["observation_id"] = sha256_digest(canonical_json({
                        "candidate_id": row["candidate_id"], "case_id": row["case_id"],
                        "repetition": row["repetition"], "evaluator_fingerprint": "different-protocol",
                    }))
                event = replace(event, payload=payload)
            events.append(event)
        with self.assertRaisesRegex(ValueError, "evaluator fingerprint"):
            RunState.replay(tuple(events))

    def test_replay_cannot_shrink_a_previously_committed_protection_set(self):
        fixture = self.fixture(iterations=2)
        fixture.run()
        events = tuple(replace(event, payload={**event.payload, "protected_case_ids": []})
                       if event.event_type == "TrainingProtectionFrozen" and event.payload["iteration"] == 1
                       else event for event in fixture.store.events())
        with self.assertRaisesRegex(ValueError, "frozen training protection"):
            RunState.replay(events)

    def test_replay_cannot_use_a_declined_trial_as_a_new_working_parent(self):
        fixture = self.fixture(iterations=2, dev=[[0, 0, 0], [0, 0, 0], [1, 0, 0]])
        fixture.run()
        declined = fixture.store.events_of_type("EvolutionRecorded")[0].payload["candidate_id"]
        events = []
        for event in fixture.store.events():
            if event.payload.get("iteration") == 1:
                if event.event_type == "TrainingProtectionFrozen":
                    event = replace(event, payload={**event.payload, "working_parent_candidate_id": declined})
                elif event.event_type == "AcceptanceDecided":
                    event = replace(event, payload={**event.payload, "parent_candidate_id": declined})
            events.append(event)
        with self.assertRaisesRegex(ValueError, "parent|protection"):
            RunState.replay(tuple(events))

    def test_composed_working_parent_from_accepted_dag_remains_supported(self):
        fixture = self.fixture(iterations=2)
        fixture.space = ComponentMapHarnessSpace(
            baseline={"version": "0", "other": "0"}, store_root=fixture.store.run_dir / "composed-candidates")
        fixture.scenario = replace(fixture.scenario, harness_space=fixture.space)
        original_run = fixture.provider.run

        async def compose(request):
            context = json.loads(request.spec.task_prompt)
            if request.spec.kind == "evolve" and context["iteration"] == 1:
                ids = context["candidate_ids"]
                output = {"parent_ids": [ids[0], ids[1]], "component_sources": {"other": ids[1]}}
            elif request.spec.kind == "diagnose_patch" and context["iteration"] == 0:
                output = {"updates": {"version": "1", "other": "1"}}
            else:
                return await original_run(request)
            return SessionResult("completed", output, "offline composition", (), (), Cost())

        fixture.provider.run = compose
        fixture.run()
        state = RunState.replay(fixture.store.events())
        composed = next(event.payload["candidate"]["candidate_id"]
                        for event in fixture.store.events_of_type("CandidateFinalized")
                        if event.payload.get("kind") == "composition")
        self.assertEqual(fixture.store.events_of_type("TrainingProtectionFrozen")[1].payload["working_parent_candidate_id"], composed)
        self.assertNotIn(composed, state.accepted_candidate_ids)
        self.assertEqual(len(state.accepted_candidate_ids), 3)
        self.assertEqual(state.protected_case_ids, ("train-0", "train-1"))


if __name__ == "__main__":
    unittest.main()
