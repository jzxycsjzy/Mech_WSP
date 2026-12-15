"""Phase 2 contract tests through the real engine, persistence, and replay."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from test_development_acceptance import (
    ArtifactRef, AutoSaddlerEngine, Case, Evaluation, Fixture, FixedTaskSelectionPolicy,
    Observation, PolicyBundle, RunState, record, sha256_digest,
)
from test_training_protection import ProtectionEvaluator
from autosaddler.v2.core.events import TRAINING_PROTECTION_SCHEMA_VERSION, operation_id


def binary_scores(passed):
    return [1] * passed + [0] * (189 - passed)


class Phase2CoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, name="run", *, counts=(127, 126), train=None, relaxed=True):
        fixture = Fixture(self.root / name, iterations=len(counts) - 1)
        self.assertIn("development_max_prompt_regression", PolicyBundle.__dataclass_fields__,
                      "The persisted engine policy must expose the allowed prompt regression")
        fixture.policies = replace(
            fixture.policies, task_selection=FixedTaskSelectionPolicy(batch_size=1),
            require_training_protection=True,
            development_max_prompt_regression=1 if relaxed else None,
        )
        fixture.evaluator = ProtectionEvaluator(
            fixture, train or [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
            [binary_scores(count) for count in counts],
        )
        fixture.scenario = replace(fixture.scenario, evaluator=fixture.evaluator,
            development_cases=tuple(Case(f"dev-{i}", "development", {}) for i in range(189)),
            test_cases=(Case("test-0", "test", {}),))
        return fixture

    def test_inclusive_one_prompt_boundary_matches_replay(self):
        for count, accepted in ((125, False), (126, True), (127, True), (128, True)):
            with self.subTest(count=count):
                fixture = self.fixture(str(count), counts=(127, count))
                fixture.run()
                event = fixture.store.events_of_type("EvolutionRecorded")[0]
                self.assertIs(event.payload["accepted"], accepted)
                state = RunState.replay(fixture.store.events())
                self.assertEqual(len(state.accepted_candidate_ids), 2 if accepted else 1)
                self.assertEqual(state.protected_case_ids, ("train-0",) if accepted else ())
                self.assertEqual(fixture.store.events_of_type("RunStarted")[0].payload[
                    "development_max_prompt_regression"], 1)

    def test_sequential_drop_uses_current_incumbent_and_exports_and_tests_it(self):
        fixture = self.fixture(counts=(127, 126, 125))
        result = fixture.run()
        transitions = fixture.store.events_of_type("EvolutionRecorded")
        self.assertEqual([event.payload["accepted"] for event in transitions], [True, True])
        current = transitions[-1].payload["candidate_id"]
        self.assertEqual(result.selected_candidate_id, current)
        self.assertEqual(result.development_score, 125 / 189)
        self.assertEqual(fixture.evaluator.calls[-1], (2, "test", ("test-0",)))
        state = RunState.replay(fixture.store.events())
        self.assertEqual(state.current_accepted_candidate_id, current)
        self.assertEqual(state.selected_candidate_id, current)
        self.assertEqual(state.protected_case_ids, ("train-0", "train-1"))
        gates = fixture.store.events_of_type("DevelopmentAcceptanceDecided")
        self.assertEqual(gates[-1].payload["verdict"]["before_score"], 126 / 189)

    def test_legacy_strict_still_rejects_tie_and_drop(self):
        for count in (126, 127):
            fixture = self.fixture(str(count), counts=(127, count), relaxed=False)
            fixture.run()
            self.assertFalse(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])

    def test_target_and_frozen_protection_are_required_before_relaxed_dev(self):
        for name, train in (("target", [[0, 0, 0], [0, 0, 0]]),
                            ("protection", [[0, 0, 0], [1, 0, 0], [0, 1, 0]])):
            counts = (127, 128) if name == "target" else (127, 126, 128)
            fixture = self.fixture(name, counts=counts, train=train)
            fixture.run()
            self.assertFalse(fixture.store.events_of_type("EvolutionRecorded")[-1].payload["accepted"])
            self.assertFalse(any(version == len(counts) - 1 and purpose == "development"
                                 for version, purpose, _ in fixture.evaluator.calls))

    def test_non_binary_and_missing_dev_coverage_fail_closed(self):
        for invalid in ("binary", "coverage"):
            fixture = self.fixture(invalid, counts=(127, 128))
            if invalid == "binary":
                fixture.evaluator.dev_scores[1][0] = 0.5
            else:
                original = fixture.evaluator.evaluate

                async def incomplete(candidate, cases, context):
                    if context.purpose == "development" and context.iteration == 0 and \
                            candidate.candidate_id != fixture.space.seed().candidate_id:
                        cases = cases[:-1]
                    return await original(candidate, cases, context)

                fixture.evaluator.evaluate = incomplete
            fixture.run()
            self.assertFalse(fixture.store.events_of_type("EvolutionRecorded")[0].payload["accepted"])

    def test_resume_rejects_policy_change_and_replay_rejects_policy_tampering(self):
        fixture = self.fixture()
        fixture.run()
        for value in (None, 0, 2):
            fixture.policies = replace(fixture.policies, development_max_prompt_regression=value)
            with self.assertRaisesRegex(ValueError, "development.*policy"):
                fixture.run()
        events = tuple(replace(event, payload={**event.payload, "development_max_prompt_regression": None})
                       if event.event_type == "RunStarted" else event for event in fixture.store.events())
        with self.assertRaisesRegex(ValueError, "development acceptance verdict"):
            RunState.replay(events)

    def test_policy_rejects_invalid_values_and_ambiguous_prompt_repetitions(self):
        fixture = self.fixture()
        for value in (True, False, -1, 0.5, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(fixture.policies, development_max_prompt_regression=value)
        with self.assertRaisesRegex(ValueError, "full DEV"):
            replace(fixture.policies, require_development_improvement=False,
                    require_training_protection=False)
        fixture.scenario = replace(fixture.scenario, evaluation_repetitions=2)
        with self.assertRaisesRegex(ValueError, "one repetition"):
            fixture.run()

    def test_replay_rejects_higher_scoring_historical_final_selection(self):
        fixture = self.fixture()
        fixture.run()
        events = tuple(replace(event, payload={**event.payload,
                       "candidate_id": fixture.space.seed().candidate_id})
                       if event.event_type == "BestCandidateSelected" else event
                       for event in fixture.store.events())
        with self.assertRaisesRegex(ValueError, "current accepted incumbent"):
            RunState.replay(events)

    def test_replay_binds_all_finalization_receipts_to_current_incumbent(self):
        fixture = self.fixture()
        fixture.run()
        for event_type in ("OptimizationCompleted", "TestEvaluationStarted", "TestEvaluationCompleted", "RunCompleted"):
            altered = []
            for event in fixture.store.events():
                if event.event_type == event_type:
                    payload = dict(event.payload)
                    if event_type == "TestEvaluationCompleted":
                        payload["evaluation"] = {**payload["evaluation"],
                            "candidate_id": fixture.space.seed().candidate_id,
                            "observations": [{**row, "candidate_id": fixture.space.seed().candidate_id}
                                             for row in payload["evaluation"]["observations"]]}
                    else:
                        key = "selected_candidate_id" if event_type == "RunCompleted" else "candidate_id"
                        payload[key] = fixture.space.seed().candidate_id
                    event = replace(event, payload=payload)
                altered.append(event)
            with self.subTest(event_type=event_type), self.assertRaisesRegex(ValueError, "current accepted incumbent"):
                RunState.replay(tuple(altered))

    def test_durable_completed_iteration_stop_preserves_seed_and_new_protection_without_test(self):
        class IntentionalStop(RuntimeError):
            pass

        fixture = self.fixture(counts=(127, 126, 125), train=[[0, 0, 1], [1, 0, 1], [1, 1, 1]])
        identity = self.seed_events(fixture)
        checkouts = []
        fixture.space.checkout = checkouts.append

        def stop_after_first(event):
            if event.event_type == "IterationCompleted":
                raise IntentionalStop("policy stopped after durable completed iteration")

        fixture.store.transition_hook = stop_after_first
        with self.assertRaises(IntentionalStop):
            self.engine(fixture, identity).run()
        state = RunState.replay(fixture.store.events())
        completed = fixture.store.events_of_type("IterationCompleted")
        self.assertEqual(len(completed), 1)
        self.assertEqual(len(fixture.store.events_of_type("IterationStarted")), 1)
        self.assertEqual(state.protected_case_ids, ("train-0", "train-2"))
        self.assertEqual(completed[0].payload["resulting_candidate_id"], state.current_accepted_candidate_id)
        self.assertEqual(checkouts[-1], state.current_accepted_candidate_id)
        self.assertEqual(len(state.accepted_candidate_ids), 2)
        self.assertFalse(fixture.store.events_of_type("RunFailed"))
        self.assertFalse(fixture.store.events_of_type("OptimizationCompleted"))
        self.assertFalse(any(purpose == "test" or version == 2 for version, purpose, _ in fixture.evaluator.calls))

    def seed_events(self, fixture, *, proof=True, score=1, fingerprint="offline",
                    proof_candidate=None, proof_ids=("train-2",), purpose="train_protection"):
        seed = fixture.space.seed()
        protection_id = sha256_digest(operation_id(fixture.store.run_id, "seed", "training-protection"))
        fixture.store.append("RunStarted", operation_id(fixture.store.run_id, "run", "start"), {
            "seed_candidate": record(seed), "require_development_improvement": True,
            "development_case_ids": [case.case_id for case in fixture.scenario.development_cases],
            "evaluation_repetitions": 1, "development_max_prompt_regression": 1,
            "require_training_protection": True,
            "training_protection_schema_version": TRAINING_PROTECTION_SCHEMA_VERSION,
            "training_case_ids": [case.case_id for case in fixture.scenario.train_cases],
            "initial_protected_case_ids": ["train-2"],
            "initial_protection_evaluation_id": protection_id,
        })
        candidate = proof_candidate or seed.candidate_id
        for kind, ids, scores, identity, evaluator in [
            ("development", tuple(case.case_id for case in fixture.scenario.development_cases),
             binary_scores(127), sha256_digest(operation_id(fixture.store.run_id, "seed", "development")), "offline"),
            *(([(purpose, proof_ids, [score] * len(proof_ids), protection_id, fingerprint)]) if proof else []),
        ]:
            candidate_id = seed.candidate_id if kind == "development" else candidate
            split = "development" if kind == "development" else "train"
            observations = tuple(Observation.create(
                candidate_id=candidate_id, case_id=case_id, split=split, repetition=0,
                disposition="success" if value == 1 else "task_failure", score=value,
                evaluator_fingerprint=evaluator, metadata={"evaluator": evaluator},
            ) for case_id, value in zip(ids, scores))
            evaluation = Evaluation(identity, candidate_id, split, kind, 0, ids,
                                    observations, ArtifactRef("evaluations/seed", "evaluation-dir"))
            fixture.store.append("EvaluationCompleted", operation_id(fixture.store.run_id, "seed",
                                 "development" if kind == "development" else "training-protection"),
                                 {"evaluation": record(evaluation)})
        return protection_id

    def engine(self, fixture, protection_id):
        return AutoSaddlerEngine(store=fixture.store, scenario=fixture.scenario,
            provider=fixture.provider, policies=fixture.policies,
            initial_protected_case_ids=("train-2",),
            initial_protection_evaluation_id=protection_id)

    def test_valid_seed_proof_initializes_protection_and_resume_binds_it(self):
        fixture = self.fixture(train=[[0, 0, 1], [1, 0, 1]])
        protection_id = self.seed_events(fixture)
        state = RunState.replay(fixture.store.events())
        self.assertEqual(state.protected_case_ids, ("train-2",))
        self.assertEqual(state.accepted_candidate_ids, (fixture.space.seed().candidate_id,))
        self.assertFalse(fixture.store.events_of_type("IterationCompleted"))
        self.engine(fixture, protection_id).run()
        self.assertEqual(fixture.store.events_of_type("TrainingProtectionFrozen")[0].payload[
            "protected_case_ids"], ["train-2"])
        state = RunState.replay(fixture.store.events())
        self.assertEqual(state.protected_case_ids, ("train-0", "train-2"))
        with self.assertRaisesRegex(ValueError, "initial protection"):
            fixture.run()

    def test_missing_seed_proof_blocks_engine_before_sampling_or_provider_work(self):
        fixture = self.fixture()
        protection_id = self.seed_events(fixture, proof=False)
        with self.assertRaisesRegex(ValueError, "initial protection"):
            self.engine(fixture, protection_id).run()
        self.assertFalse(fixture.store.events_of_type("BatchSampled"))
        self.assertEqual(fixture.prompts.contexts, [])
        self.assertEqual(fixture.evaluator.calls, [])

    def test_missing_seed_proof_blocks_replay_before_sampling(self):
        fixture = self.fixture()
        self.seed_events(fixture, proof=False)
        fixture.store.append("BatchSampled", "forged:batch", {"iteration": 0, "case_ids": ["train-0"]})
        with self.assertRaisesRegex(ValueError, "initial protection"):
            RunState.replay(fixture.store.events())

    def test_bad_pinned_seed_proof_is_rejected(self):
        for name, options in (
            ("failed", {"score": 0}), ("fractional", {"score": 0.5}),
            ("fingerprint", {"fingerprint": "other"}),
            ("candidate", {"proof_candidate": "sha256:other"}),
            ("coverage", {"proof_ids": ("train-1",)}),
            ("purpose", {"purpose": "train_after"}),
        ):
            with self.subTest(name=name):
                fixture = self.fixture(name)
                self.seed_events(fixture, **options)
                with self.assertRaises(ValueError):
                    RunState.replay(fixture.store.events())

    def test_unpinned_or_incomplete_seed_evidence_cannot_initialize_protection(self):
        for tamper in ("unpin", "repetition", "spoofed_fingerprint", "duplicate_proof"):
            fixture = self.fixture(tamper)
            identity = self.seed_events(fixture)
            altered = []
            for event in fixture.store.events():
                if event.event_type == "EvaluationCompleted" and event.payload["evaluation"]["evaluation_id"] == identity:
                    evaluation = dict(event.payload["evaluation"])
                    if tamper == "unpin":
                        evaluation["evaluation_id"] = "sha256:arbitrary-proof"
                    elif tamper == "repetition":
                        evaluation["observations"] = [{**row, "repetition": 1}
                                                      for row in evaluation["observations"]]
                    elif tamper == "spoofed_fingerprint":
                        evaluation["observations"] = [{**row, "metadata": {"evaluator": "spoofed"}}
                                                      for row in evaluation["observations"]]
                    event = replace(event, payload={"evaluation": evaluation})
                    if tamper == "duplicate_proof":
                        altered.append(event)
                altered.append(event)
            if tamper == "unpin":
                state = RunState.replay(tuple(altered))
                self.assertFalse(state.initial_protection_verified)
                self.assertEqual(state.protected_case_ids, ())
            else:
                with self.subTest(tamper=tamper), self.assertRaises(ValueError):
                    RunState.replay(tuple(altered))


if __name__ == "__main__":
    unittest.main()
