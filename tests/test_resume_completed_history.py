"""Resume cost and side effects through the real engine and persisted event store."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from test_development_acceptance import (
    AutoSaddlerEngine, BudgetPolicy, Cost, Fixture, LocalRunStore, RunState,
)


class ReachedBoundary(RuntimeError):
    pass


class MeasuredEngine(AutoSaddlerEngine):
    """Count actual state reconstruction; never replace the production replay."""

    def __init__(self, fixture):
        super().__init__(store=fixture.store, scenario=fixture.scenario,
                         provider=fixture.provider, policies=fixture.policies)
        self.state_reads = 0

    def _state(self):
        self.state_reads += 1
        return super()._state()


class ResumeCompletedHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def reopen(self, fixture, hook=None):
        fixture.store = LocalRunStore(run_dir=fixture.store.run_dir,
                                     run_id="offline", transition_hook=hook)
        fixture.evaluator.store = fixture.store
        fixture.scenario.evidence_builder.store = fixture.store

    def test_resume_reaches_interrupted_iteration_without_replaying_completed_history(self):
        state_reads = []
        for completed in (1, 12):
            with self.subTest(completed=completed):
                def stop_at_started(event):
                    if event.event_type == "IterationStarted" and event.payload["iteration"] == completed:
                        raise ReachedBoundary("unfinished iteration started")

                fixture = Fixture(self.root / str(completed), iterations=completed + 1,
                                  train_scores=[[1, 1, 1]], hook=stop_at_started)
                fixture.policies = replace(fixture.policies, parent_selection_mode="event_triggered")
                with self.assertRaises(ReachedBoundary):
                    fixture.run()
                prefix = fixture.store.events_path.read_bytes()
                old_calls = list(fixture.evaluator.calls)
                old_prompts = list(fixture.prompts.contexts)

                def stop_at_sampled(event):
                    if event.event_type == "BatchSampled" and event.payload["iteration"] == completed:
                        raise ReachedBoundary("unfinished iteration reached")

                self.reopen(fixture, stop_at_sampled)
                engine = MeasuredEngine(fixture)
                with self.assertRaisesRegex(ReachedBoundary, "reached"):
                    engine.run()
                state_reads.append(engine.state_reads)
                self.assertTrue(fixture.store.events_path.read_bytes().startswith(prefix))
                self.assertEqual(fixture.evaluator.calls, old_calls)
                self.assertEqual(fixture.prompts.contexts, old_prompts)
                self.assertEqual(len(fixture.store.events_of_type("IterationCompleted")), completed)

                self.reopen(fixture)
                result = fixture.run()
                self.assertEqual(result.iterations, completed + 1)
                self.assertEqual([event.payload["iteration"]
                                  for event in fixture.store.events_of_type("IterationStarted")],
                                 list(range(completed + 1)))
                self.assertEqual([event.payload["iteration"]
                                  for event in fixture.store.events_of_type("IterationCompleted")],
                                 list(range(completed + 1)))
                self.assertEqual(len(fixture.store.events_of_type("ParentSelectionDecided")), completed + 1)
                self.assertFalse(fixture.store.events_of_type("SessionStarted"))
                self.assertEqual([purpose for _, purpose, _ in fixture.evaluator.calls[len(old_calls):]],
                                 ["train_before", "test"])
                self.assertEqual(result.selected_candidate_id, fixture.space.seed().candidate_id)
                calls_after_completion = list(fixture.evaluator.calls)
                journal_after_completion = fixture.store.events_path.read_bytes()
                self.assertEqual(fixture.run(), result)
                self.assertEqual(fixture.evaluator.calls, calls_after_completion)
                self.assertEqual(fixture.store.events_path.read_bytes(), journal_after_completion)
                fixture.store.validate_integrity()

        # A longer closed prefix must not consume the bounded recovery window.
        # This counts real replay work, rather than imposing a machine-dependent time limit.
        self.assertLessEqual(state_reads[1], state_reads[0] + 1,
                             f"Closed history amplified state reconstruction: {state_reads}")

    def pending_reflection(self, name, iterations, *, record_rollouts=False):
        def stop_after_completion(event):
            if event.event_type == "IterationCompleted" and event.payload["iteration"] == 0:
                raise ReachedBoundary("accepted iteration committed before reflection")

        fixture = Fixture(self.root / name, iterations=iterations, hook=stop_after_completion,
                          dev_scores=[[0, 0, 0], [1, 1, 0], [1, 0, 0]])
        if record_rollouts:
            evaluate = fixture.evaluator.evaluate

            async def evaluate_with_attempts(candidate, cases, context):
                attempts = {
                    (case.case_id, repetition): context.attempt_sink.start(
                        candidate_id=candidate.candidate_id, case_id=case.case_id,
                        repetition=repetition,
                    )[0]
                    for case in cases for repetition in range(context.repetitions)
                }
                result = await evaluate(candidate, cases, context)
                for observation in result.observations:
                    context.attempt_sink.complete(
                        attempts[(observation.case_id, observation.repetition)],
                        observation, Cost(rollouts=1),
                    )
                return result

            fixture.evaluator.evaluate = evaluate_with_attempts
        with self.assertRaises(ReachedBoundary):
            fixture.run()
        state = RunState.replay(fixture.store.events())
        self.assertEqual(len(state.pending_obligations), 1)
        self.assertEqual(len(state.accepted_candidate_ids), 2)
        return fixture

    def test_pending_reflection_is_drained_before_first_unfinished_iteration(self):
        fixture = self.pending_reflection("deferred-before-work", 2)
        prior_calls = list(fixture.evaluator.calls)

        def stop_before_work(event):
            if event.event_type == "IterationStarted" and event.payload["iteration"] == 1:
                raise ReachedBoundary("next work")

        self.reopen(fixture, stop_before_work)
        with self.assertRaises(ReachedBoundary):
            fixture.run()
        state = RunState.replay(fixture.store.events())
        self.assertFalse(state.pending_obligations)
        self.assertEqual(len(fixture.store.events_of_type("DeferredWorkCompleted")), 1)
        reflected = fixture.store.events_of_type("DeferredWorkCompleted")[0]
        next_started = fixture.store.events_of_type("IterationStarted")[-1]
        self.assertLess(reflected.sequence, next_started.sequence)
        self.assertEqual(fixture.evaluator.calls, prior_calls)
        self.assertEqual(sum(kind == "reflect" for kind, _ in fixture.prompts.contexts), 1)
        self.assertEqual(len(fixture.store.events_of_type("EvolutionRecorded")), 1)

    def test_exhausted_rollout_budget_prevents_new_work_but_finishes_deferred_and_test(self):
        fixture = self.pending_reflection("exhausted-budget", 3, record_rollouts=True)
        before = RunState.replay(fixture.store.events())
        self.assertGreater(before.attempted_rollouts, 0)
        fixture.policies = replace(fixture.policies, budget=BudgetPolicy(before.attempted_rollouts, 3))
        prior_calls = list(fixture.evaluator.calls)
        prior_prompts = len(fixture.prompts.contexts)
        self.reopen(fixture)
        result = fixture.run()
        self.assertEqual(result.iterations, 1)
        self.assertEqual([purpose for _, purpose, _ in fixture.evaluator.calls[len(prior_calls):]], ["test"])
        self.assertEqual([kind for kind, _ in fixture.prompts.contexts[prior_prompts:]], ["reflect"])
        self.assertFalse(RunState.replay(fixture.store.events()).pending_obligations)
        self.assertEqual(len(fixture.store.events_of_type("DeferredWorkCompleted")), 1)
        self.assertEqual(len(fixture.store.events_of_type("IterationStarted")), 1)
        self.assertEqual(len(fixture.store.events_of_type("EvolutionRecorded")), 1)
        self.assertEqual(result.selected_candidate_id, before.current_accepted_candidate_id)

    def test_all_iterations_completed_still_drains_reflection_before_final_test(self):
        fixture = self.pending_reflection("all-iterations-closed", 1)
        self.reopen(fixture)
        result = fixture.run()
        events = fixture.store.events()
        reflected = next(event for event in events if event.event_type == "DeferredWorkCompleted")
        test = next(event for event in events if event.event_type == "TestEvaluationStarted")
        self.assertLess(reflected.sequence, test.sequence)
        self.assertEqual(result.iterations, 1)
        self.assertEqual(sum(kind == "reflect" for kind, _ in fixture.prompts.contexts), 1)
        self.assertEqual(sum(purpose == "test" for _, purpose, _ in fixture.evaluator.calls), 1)
        self.assertFalse(RunState.replay(events).pending_obligations)


if __name__ == "__main__":
    unittest.main()
