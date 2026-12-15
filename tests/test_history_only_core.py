"""History-only acceptance against the real engine, event store and replay."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from test_training_protection import ProtectionEvaluator
from test_development_acceptance import Fixture, PolicyBundle, RunState, FixedTaskSelectionPolicy
from autosaddler.v2.core.engine import AutoSaddlerEngine
from autosaddler.v2.core.domain import sha256_digest, Case
from autosaddler.v2.core.events import operation_id
from autosaddler.v2.core.policies import CoverageSafeMatchedValidStrictImprovement


class HistoryOnlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, name="run", *, scores=None, iterations=3, hook=None, mode="incumbent_only"):
        self.assertIn("history_only_acceptance", PolicyBundle.__dataclass_fields__)
        f = Fixture(self.root / name, iterations=iterations, mode=False, hook=hook)
        f.policies = replace(f.policies, task_selection=FixedTaskSelectionPolicy(batch_size=1),
            require_training_protection=True, history_only_acceptance=True,
            training_protection_max_failures=1, protect_skipped_cases=True,
            parent_selection_mode=mode)
        f.evaluator = ProtectionEvaluator(f, scores or [[0,0,0], [1,0,0], [0,1,0], [0,0,1]], [])
        f.scenario = replace(f.scenario, evaluator=f.evaluator, development_cases=(),
            allow_empty_development=True, test_cases=())
        f.checkouts = []
        f.space.checkout = f.checkouts.append
        return f

    def test_total_history_debt_cannot_accumulate_one_loss_per_edit(self):
        f = self.fixture()
        result = f.run()
        self.assertEqual([e.payload["accepted"] for e in f.store.events_of_type("EvolutionRecorded")],
                         [True, True, False])
        state = RunState.replay(f.store.events())
        self.assertEqual(state.protected_case_ids, ("train-0", "train-1"))
        self.assertEqual(result.selected_candidate_id, state.current_accepted_candidate_id)
        self.assertEqual(f.checkouts[-1], state.current_accepted_candidate_id)
        self.assertIsNone(result.development_score)
        self.assertFalse(any(purpose == "development" for _, purpose, _ in f.evaluator.calls))
        self.assertFalse(f.store.events_of_type("DevelopmentGateDecided"))
        self.assertEqual(f.run().selected_candidate_id, result.selected_candidate_id)

    def test_successful_skips_join_history_and_rejected_targets_do_not(self):
        f = self.fixture(scores=[[1,0,0], [1,0,0], [0,1,0], [0,0,1]])
        f.run()
        state = RunState.replay(f.store.events())
        self.assertEqual(state.protected_case_ids, ("train-0", "train-1"))
        self.assertEqual(len(f.store.events_of_type("HistoricalCasePassed")), 1)
        self.assertEqual([e.payload["accepted"] for e in f.store.events_of_type("EvolutionRecorded")],
                         [True, False])
        self.assertIn((3, "train_protection", ("train-0", "train-1", "train-2")), f.evaluator.calls)

    def test_target_failure_cannot_spend_history_allowance(self):
        f = self.fixture(scores=[[0,0,0], [0,0,0]], iterations=1)
        f.run()
        self.assertEqual(len(RunState.replay(f.store.events()).accepted_candidate_ids), 1)

    def test_crash_resume_does_not_duplicate_or_forget_history(self):
        for boundary in ("HistoricalCasePassed", "TrainingProtectionDecided", "HistoryAcceptanceDecided", "EvolutionRecorded"):
            with self.subTest(boundary=boundary):
                def crash(event):
                    if event.event_type == boundary:
                        raise InterruptedError("durable boundary")
                f = self.fixture(boundary, scores=[[1,0,0], [1,0,0], [0,1,0], [0,0,1]], hook=crash)
                with self.assertRaises(InterruptedError):
                    f.run()
                f.store.transition_hook = None
                f.run()
                self.assertEqual(RunState.replay(f.store.events()).protected_case_ids, ("train-0", "train-1"))
                self.assertEqual(len(f.store.events_of_type("HistoricalCasePassed")), 1)
                self.assertEqual(len(f.store.events_of_type("HistoryAcceptanceDecided")), 2)

    def test_replay_rejects_forged_acceptance_and_skip_receipts(self):
        f = self.fixture(scores=[[1,0,0], [1,0,0], [0,1,0], [0,0,1]])
        f.run()
        for removed in ("HistoryAcceptanceDecided", "HistoricalCasePassed"):
            with self.subTest(removed=removed), self.assertRaises(ValueError):
                RunState.replay(tuple(e for e in f.store.events() if e.event_type != removed))
        for key, value in (("training_protection_max_failures", 2), ("protect_skipped_cases", False)):
            f.policies = replace(f.policies, **{key:value})
            with self.assertRaises(ValueError):
                f.run()
            f.policies = replace(f.policies, training_protection_max_failures=1, protect_skipped_cases=True)

    def test_alternate_parent_pass_adopts_only_after_full_history_check(self):
        # Iter0 seed passes A; iter1 child repairs B but loses A; iter2 selects seed
        # which passes C. It may be adopted because only B is lost from H={A,B}.
        f = self.fixture(scores=[[1,0,1], [1,0,1], [0,1,0]], mode="every_case")
        f.run()
        events = f.store.events_of_type("EvolutionRecorded")
        self.assertEqual([e.payload["accepted"] for e in events], [True, True])
        self.assertEqual(RunState.replay(f.store.events()).current_accepted_candidate_id, f.space.seed().candidate_id)
        self.assertEqual(RunState.replay(f.store.events()).protected_case_ids, ("train-0", "train-1", "train-2"))
        self.assertEqual(len([k for k, _ in f.prompts.contexts if k == "diagnose_patch"]), 1)

    def test_initial_history_is_really_evaluated_before_any_iteration(self):
        f = self.fixture(scores=[[1,0,0]], iterations=1)
        identity = sha256_digest(operation_id(f.store.run_id, "seed", "training-protection"))
        def run():
            return AutoSaddlerEngine(store=f.store, scenario=f.scenario, provider=f.provider,
                policies=f.policies, initial_protected_case_ids=("train-0",),
                initial_protection_evaluation_id=identity).run()
        run()
        self.assertEqual(f.evaluator.calls, [(0,"train_protection",("train-0",)), (0,"train_before",("train-0",))])
        events = f.store.events()
        proof = next(e for e in events if e.event_type == "EvaluationCompleted")
        self.assertLess(proof.sequence, next(e.sequence for e in events if e.event_type == "IterationStarted"))
        run()
        self.assertEqual(len(f.evaluator.calls), 2)

    def test_initial_failed_case_cannot_be_imported_as_passed_history(self):
        f = self.fixture(iterations=1)
        identity = sha256_digest(operation_id(f.store.run_id, "seed", "training-protection"))
        with self.assertRaisesRegex(ValueError, "initial protection"):
            AutoSaddlerEngine(store=f.store, scenario=f.scenario, provider=f.provider,
                policies=f.policies, initial_protected_case_ids=("train-0",),
                initial_protection_evaluation_id=identity).run()
        self.assertFalse(f.store.events_of_type("IterationStarted"))

    def test_test_is_final_incumbent_only_and_old_best_cannot_be_substituted(self):
        f = self.fixture()
        f.scenario = replace(f.scenario, test_cases=(Case("test-0", "test", {}),))
        result = f.run()
        self.assertEqual(f.evaluator.calls[-1], (2,"test",("test-0",)))
        self.assertEqual(result.test_score, 0)
        for kind in ("BestCandidateSelected", "OptimizationCompleted"):
            events = tuple(replace(e, payload={**dict(e.payload), "candidate_id":f.space.seed().candidate_id})
                           if e.event_type == kind else e for e in f.store.events())
            with self.assertRaises(ValueError):
                RunState.replay(events)

    def test_incomplete_or_invalid_history_is_never_a_tolerated_failure(self):
        for invalid in ("invalid", "subset", "candidate"):
            with self.subTest(invalid=invalid):
                f = self.fixture(invalid, scores=[[1,0,0], [1,0,0], [0,1,0]], iterations=2)
                f.evaluator.invalid = invalid
                f.run()
                self.assertEqual(RunState.replay(f.store.events()).accepted_candidate_ids, (f.space.seed().candidate_id,))

    def test_invalid_target_evaluation_declines_with_replayable_evidence(self):
        f = self.fixture(scores=[[0,0,0], [None,0,0]], iterations=1)
        f.policies = replace(f.policies, acceptance=CoverageSafeMatchedValidStrictImprovement())
        result = f.run()
        self.assertEqual(result.selected_candidate_id, f.space.seed().candidate_id)
        self.assertEqual(f.run().selected_candidate_id, result.selected_candidate_id)

    def test_adoption_resumes_after_formal_acceptance_without_turning_into_skip(self):
        def crash(event):
            if event.event_type == "EvolutionRecorded" and event.payload.get("iteration") == 2:
                raise InterruptedError("adoption accepted")
        f = self.fixture(scores=[[1,0,1], [1,0,1], [0,1,0]], mode="event_triggered", hook=crash)
        with self.assertRaises(InterruptedError):
            f.run()
        f.store.transition_hook = None
        f.run()
        self.assertEqual(f.store.events_of_type("IterationCompleted")[-1].payload["outcome"], "accepted")
        self.assertEqual([e.payload["iteration"] for e in f.store.events_of_type("HistoricalCasePassed")], [0])


if __name__ == "__main__":
    unittest.main()
