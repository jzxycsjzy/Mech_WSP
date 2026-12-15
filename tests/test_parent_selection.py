"""Offline parent scheduling tests against durable events and the real engine."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from test_development_acceptance import AutoSaddlerEngine, Fixture, PolicyBundle, RunEvent


class ParentSelectionTests(unittest.TestCase):
    def setUp(self):
        self.assertIn("parent_selection_mode", PolicyBundle.__dataclass_fields__,
                      "The engine must expose the opt-in parent selection protocol")
        from autosaddler.v2.core.parent_selection import ParentSelectionState
        self.replay = ParentSelectionState.replay
        self.events = []
        self.add("RunStarted", seed_candidate={"candidate_id": "sha256:seed"})
        self.add("ParentSelectionPolicyEnabled", schema_version="autosaddler-parent-selection/v1",
                 mode="event_triggered", failure_threshold=5, effective_iteration=0,
                 accepted_candidate_ids=["sha256:seed"], incumbent_candidate_id="sha256:seed")

    def add(self, event_type, *, event_operation=None, **payload):
        event = RunEvent.create(sequence=len(self.events) + 1, run_id="offline",
                                event_type=event_type,
                                operation_id=event_operation or f"offline:{len(self.events)}",
                                payload=payload)
        self.events.append(event)
        return event

    def state(self):
        return self.replay(tuple(self.events))

    def decision(self, iteration):
        payload = self.state().decision(iteration)
        self.add("ParentSelectionDecided", **payload)
        return payload

    def evaluation(self, iteration, *, scores=(1,), purpose="train_before", repetitions=1,
                   expected_ids=None, parent="sha256:seed"):
        from test_development_acceptance import ArtifactRef, Evaluation, Observation, record
        split = "development" if purpose == "development" else "train"
        case_ids = tuple(f"{split}-{index}" for index in range(len(scores)))
        started = self.add("EvaluationStarted", iteration=iteration, purpose=purpose, split=split,
                           candidate_id=parent, case_ids=list(expected_ids or case_ids))
        evaluation = Evaluation(
            f"eval-{started.sequence}", parent, split, purpose, iteration, case_ids,
            tuple(Observation.create(candidate_id=parent, case_id=case_id, split=split,
                                     repetition=repetition, disposition="success" if score else "task_failure",
                                     score=score, evaluator_fingerprint="offline")
                  for case_id, score in zip(case_ids, scores, strict=True)
                  for repetition in range(repetitions)),
            ArtifactRef("evaluations/fixture", "evaluation-dir"),
        )
        self.add("EvaluationCompleted", event_operation=started.operation_id, evaluation=record(evaluation))

    def complete(self, iteration, *, skip=False, accepted=False, parent="sha256:seed", infrastructure=False):
        if skip:
            self.evaluation(iteration, parent=parent)
        else:
            self.add("SessionStarted", iteration=iteration, stage="proposal.patch", candidate_id=parent)
            self.add("SessionFailed" if infrastructure else "SessionCompleted",
                     iteration=iteration, stage="proposal.patch")
        if accepted:
            self.add("EvolutionRecorded", iteration=iteration, candidate_id="sha256:new", accepted=True)
        classification = self.state().classify(iteration, accepted=accepted,
                                              outcome="no_training_failures" if skip else "declined")
        self.add("IterationCompleted", iteration=iteration, accepted=accepted,
                 outcome="no_training_failures" if skip else "declined",
                 parent_selection_outcome=classification)

    def test_skip_does_not_count_or_break_five_completed_incumbent_failures(self):
        for iteration in range(7):
            self.assertEqual(self.decision(iteration)["action"], "incumbent")
            self.complete(iteration, skip=iteration in {1, 4})
        decision = self.state().decision(7)
        self.assertEqual(decision["action"], "evolve")
        self.assertEqual(decision["reasons"], ["patch_failure_threshold"])
        self.assertEqual(decision["failures_since_selection"], 5)

    def test_actual_selection_consumes_window_even_when_it_selects_same_parent(self):
        for iteration in range(5):
            self.decision(iteration)
            self.complete(iteration)
        self.decision(5)
        # A persisted decision alone has not yet invoked selection.
        self.assertEqual(self.state().failure_count, 5)
        self.add("SessionStarted", iteration=5, stage="proposal.selection")
        self.add("SessionStarted", iteration=5, stage="proposal.selection")
        self.assertEqual(self.state().failure_count, 0)
        self.complete(5)
        for iteration in range(6, 10):
            self.assertEqual(self.decision(iteration)["action"], "incumbent")
            self.complete(iteration)
        self.assertEqual(self.state().decision(10)["action"], "evolve")

    def test_accept_resets_and_only_accepted_pool_addition_triggers_selection(self):
        self.decision(0)
        self.complete(0)
        self.add("CandidateFinalized", candidate={"candidate_id": "rejected-draft"})
        self.assertEqual(self.decision(1)["action"], "incumbent")
        self.complete(1, accepted=True)
        self.assertEqual(self.state().failure_count, 0)
        decision = self.state().decision(2)
        self.assertEqual(decision["reasons"], ["accepted_candidates_added"])
        self.assertEqual(decision["eligible_candidate_ids"], ["sha256:seed", "sha256:new"])
        self.assertEqual(decision["incumbent_candidate_id"], "sha256:new")

    def test_infrastructure_and_alternate_parent_failures_are_separate(self):
        self.decision(0)
        self.complete(0, infrastructure=True)
        self.decision(1)
        self.complete(1, parent="historical-or-composed")
        self.assertEqual(self.state().failure_count, 0)
        self.assertEqual(self.state().outcomes, {0: "infrastructure_failure", 1: "alternate_parent_failure"})

    def test_patch_parent_must_match_frozen_transaction_before_failure_attribution(self):
        self.decision(0)
        self.add("TrainingProtectionFrozen", iteration=0,
                 working_parent_candidate_id="historical", incumbent_candidate_id="sha256:seed")
        self.add("SessionStarted", iteration=0, stage="proposal.patch", candidate_id="sha256:seed")
        with self.assertRaisesRegex(ValueError, "frozen working parent"):
            self.state()

    def test_completed_budget_noop_counts_once_and_replay_is_stable(self):
        self.decision(0)
        self.add("SessionFailed", iteration=0, stage="proposal.patch", status="interrupted")
        self.complete(0)  # A completed budget no-op follows this exact durable session path.
        before = self.state()
        self.events.append(self.events[-1])
        after = self.state()
        self.assertEqual(after.failure_count, 1)
        self.assertEqual(after.outcomes, before.outcomes)
        self.assertEqual(after.decision(1), before.decision(1))

    def test_invalid_evaluation_receipt_is_infrastructure_not_model_failure(self):
        self.decision(0)
        self.add("EvaluationCompleted", evaluation={"iteration": 0, "observations": [{"score": None}]})
        self.complete(0)
        self.assertEqual(self.state().outcomes[0], "infrastructure_failure")
        self.assertEqual(self.state().failure_count, 0)

    def test_explicit_branch_and_composition_requests_are_audited(self):
        for kind in ("branch", "composition"):
            request = self.add("ParentSelectionRequested", iteration=0, kind=kind,
                               rationale="predeclared exploration", origin="experiment_plan")
            decision = self.state().decision(0)
            self.assertEqual(decision["action"], "evolve")
            self.assertIn(f"explicit_{kind}_request", decision["reasons"])
            self.assertIn(request.operation_id, decision["request_operation_ids"])

    def test_replay_rejects_tampered_decision_and_completion_classification(self):
        decision = self.state().decision(0)
        self.add("ParentSelectionDecided", **{**decision, "action": "evolve"})
        with self.assertRaisesRegex(ValueError, "decision"):
            self.state()
        self.events.pop()
        self.decision(0)
        self.complete(0)
        self.events[-1] = replace(self.events[-1], payload={
            **self.events[-1].payload, "parent_selection_outcome": "skipped"})
        with self.assertRaisesRegex(ValueError, "outcome"):
            self.state()

    def test_completion_cannot_relabel_formal_acceptance_as_failure(self):
        self.decision(0)
        self.complete(0, accepted=True)
        self.events[-1] = replace(self.events[-1], payload={
            **self.events[-1].payload, "accepted": False,
            "parent_selection_outcome": "incumbent_patch_failure"})
        with self.assertRaisesRegex(ValueError, "acceptance"):
            self.state()

    def test_skip_requires_successful_train_before_receipt(self):
        self.decision(0)
        with self.assertRaisesRegex(ValueError, "skip|Skipped"):
            self.state().classify(0, accepted=False, outcome="no_training_failures")
        self.evaluation(0, scores=(0,))
        with self.assertRaisesRegex(ValueError, "skip|Skipped"):
            self.state().classify(0, accepted=False, outcome="no_training_failures")

    def test_skip_rejects_all_success_receipt_with_incomplete_case_coverage(self):
        self.decision(0)
        self.evaluation(0, expected_ids=("train-0", "train-1"))
        with self.assertRaisesRegex(ValueError, "skip|Skipped"):
            self.state().classify(0, accepted=False, outcome="no_training_failures")

    def test_enabled_boundary_does_not_retroactively_count_old_iterations(self):
        self.events.pop()
        for iteration in range(7):
            self.add("IterationStarted", iteration=iteration)
            self.add("SessionStarted", iteration=iteration, stage="proposal.patch", candidate_id="sha256:seed")
            self.add("SessionCompleted", iteration=iteration, stage="proposal.patch")
            self.add("IterationCompleted", iteration=iteration, accepted=False, outcome="declined")
        self.add("IterationStarted", iteration=7)
        self.add("ParentSelectionPolicyEnabled", schema_version="autosaddler-parent-selection/v1",
                 mode="event_triggered", failure_threshold=5, effective_iteration=8,
                 accepted_candidate_ids=["sha256:seed"], incumbent_candidate_id="sha256:seed")
        self.add("IterationCompleted", iteration=7, accepted=False, outcome="declined")
        self.assertEqual(self.state().failure_count, 0)
        self.assertEqual(self.state().decision(8)["action"], "incumbent")

    def test_replay_rejects_protocol_boundary_covering_started_legacy_iteration(self):
        self.events.pop()
        self.add("IterationStarted", iteration=0)
        self.add("ParentSelectionPolicyEnabled", schema_version="autosaddler-parent-selection/v1",
                 mode="event_triggered", failure_threshold=5, effective_iteration=0,
                 accepted_candidate_ids=["sha256:seed"], incumbent_candidate_id="sha256:seed")
        with self.assertRaisesRegex(ValueError, "enablement"):
            self.state()


class ParentSelectionEngineTests(unittest.TestCase):
    def fixture(self, path, *, iterations=2, mode="event_triggered", hook=None):
        from test_training_protection import ProtectionEvaluator
        from test_development_acceptance import FixedTaskSelectionPolicy
        fixture = Fixture(path, iterations=iterations, hook=hook)
        fixture.policies = replace(fixture.policies, parent_selection_mode=mode,
                                   require_training_protection=True,
                                   task_selection=FixedTaskSelectionPolicy(batch_size=1))
        fixture.evaluator = ProtectionEvaluator(fixture,
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
        fixture.scenario = replace(fixture.scenario, evaluator=fixture.evaluator, test_cases=())
        return fixture

    def test_incumbent_only_uses_latest_accepted_parent_without_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), mode="incumbent_only")
            fixture.run()
            frozen = fixture.store.events_of_type("TrainingProtectionFrozen")
            self.assertTrue(all(event.payload["working_parent_candidate_id"] ==
                                event.payload["incumbent_candidate_id"] for event in frozen))
            self.assertEqual(sum(kind == "evolve" for kind, _ in fixture.prompts.contexts), 0)

    def test_replay_rejects_relabelled_skip_when_patch_entered(self):
        from test_development_acceptance import RunState
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), iterations=1)
            fixture.evaluator.train_scores[1] = [0, 0, 0]
            fixture.run()
            events = tuple(replace(event, payload={**event.payload,
                "outcome": "no_training_failures", "parent_selection_outcome": "skipped"})
                if event.event_type == "IterationCompleted" else event for event in fixture.store.events())
            with self.assertRaisesRegex(ValueError, "skip|Skipped"):
                RunState.replay(events)

    def test_incomplete_development_cases_or_repetitions_are_infrastructure(self):
        from test_development_acceptance import RunState
        for invalid, repetitions in (("subset", 1), ("repetition", 2)):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory:
                fixture = Fixture(Path(directory), iterations=1, invalid=invalid, repetitions=repetitions)
                fixture.policies = replace(fixture.policies, parent_selection_mode="event_triggered")
                fixture.run()
                state = RunState.replay(fixture.store.events()).parent_selection
                self.assertEqual(state.outcomes, {0: "infrastructure_failure"})
                self.assertEqual(state.failure_count, 0)
                verdict = fixture.store.events_of_type("DevelopmentAcceptanceDecided")[0].payload["verdict"]
                self.assertIsNone(verdict["after_score"])

    def test_incomplete_protection_cases_or_repetitions_are_infrastructure(self):
        from test_development_acceptance import RunState
        for invalid, repetitions, failing_iteration in (("subset", 1, 1), ("repetition", 2, 0)):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory:
                fixture = self.fixture(Path(directory), iterations=failing_iteration + 1,
                                       mode="incumbent_only")
                fixture.evaluator.invalid = invalid
                fixture.scenario = replace(fixture.scenario, evaluation_repetitions=repetitions)
                fixture.run()
                state = RunState.replay(fixture.store.events()).parent_selection
                self.assertEqual(state.outcomes[failing_iteration], "infrastructure_failure")
                self.assertEqual(state.failure_count, 0)

    def test_candidate_addition_allows_historical_parent_and_multicomponent_dag(self):
        from test_development_acceptance import Cost, RunState, SessionResult
        from autosaddler.v2.harness.component_map import ComponentMapHarnessSpace
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), iterations=3)
            fixture.space = ComponentMapHarnessSpace(baseline={"version": "0", "other": "0"},
                                                     store_root=Path(directory) / "compose")
            fixture.scenario = replace(fixture.scenario, harness_space=fixture.space)
            # First proposal accepts; composition proposal fails; third tries incumbent again.
            fixture.evaluator.train_scores[2] = [0, 0, 0]
            original_run = fixture.provider.run

            async def compose(request):
                context = json.loads(request.spec.task_prompt)
                if request.spec.kind == "evolve":
                    ids = context["candidate_ids"]
                    output = {"parent_ids": [ids[0], ids[1]], "component_sources": {"other": ids[1]}}
                elif request.spec.kind == "diagnose_patch" and context["iteration"] == 0:
                    output = {"updates": {"version": "1", "other": "1"}}
                else:
                    return await original_run(request)
                return SessionResult("completed", output, "offline", (), (), Cost())

            fixture.provider.run = compose
            fixture.run()
            state = RunState.replay(fixture.store.events())
            frozen = fixture.store.events_of_type("TrainingProtectionFrozen")
            self.assertNotEqual(frozen[1].payload["working_parent_candidate_id"],
                                frozen[1].payload["incumbent_candidate_id"])
            self.assertEqual(state.parent_selection.outcomes[1], "alternate_parent_failure")
            self.assertEqual(frozen[2].payload["working_parent_candidate_id"],
                             frozen[2].payload["incumbent_candidate_id"])
            decisions = fixture.store.events_of_type("ParentSelectionDecided")
            self.assertEqual(decisions[1].payload["reasons"], ["accepted_candidates_added"])
            self.assertEqual(decisions[2].payload["action"], "incumbent")
            self.assertEqual(len(frozen[1].payload["protected_case_ids"]), 1)

    def test_resume_reuses_durable_decision_and_does_not_repeat_selection_or_count(self):
        from test_development_acceptance import RunState
        with tempfile.TemporaryDirectory() as directory:
            def stop(event):
                if event.event_type == "SessionCompleted" and event.payload.get("stage") == "proposal.selection":
                    raise RuntimeError("crash after persisted selection")
            fixture = self.fixture(Path(directory), hook=stop)
            with self.assertRaisesRegex(RuntimeError, "crash"):
                fixture.run()
            fixture.store.transition_hook = None
            fixture.run()
            starts = [event for event in fixture.store.events_of_type("SessionStarted")
                      if event.payload.get("stage") == "proposal.selection"]
            self.assertEqual(len(starts), 1)
            state = RunState.replay(fixture.store.events())
            self.assertEqual(set(state.parent_selection.outcomes), {0, 1})

    def test_protocol_enablement_preserves_already_started_legacy_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            def stop(event):
                if event.event_type == "SessionCompleted" and event.payload.get("stage") == "proposal.selection":
                    raise RuntimeError("legacy checkpoint")
            fixture = self.fixture(Path(directory), mode="every_case", hook=stop)
            with self.assertRaisesRegex(RuntimeError, "legacy checkpoint"):
                fixture.run()
            fixture.store.transition_hook = None
            fixture.policies = replace(fixture.policies, parent_selection_mode="event_triggered")
            fixture.run()
            enabled = fixture.store.events_of_type("ParentSelectionPolicyEnabled")[0]
            self.assertEqual(enabled.payload["effective_iteration"], 1)
            decisions = fixture.store.events_of_type("ParentSelectionDecided")
            self.assertEqual([event.payload["iteration"] for event in decisions], [1])
            starts = [event.payload["iteration"] for event in fixture.store.events_of_type("SessionStarted")
                      if event.payload.get("stage") == "proposal.selection"]
            self.assertEqual(starts, [0, 1])  # New accepted candidate from finishing legacy iteration 0.
            fixture.policies = replace(fixture.policies, parent_selection_mode="incumbent_only")
            with self.assertRaisesRegex(ValueError, "parent selection protocol"):
                fixture.run()

    def test_protocol_enablement_preserves_inflight_seed_evaluation_request(self):
        from test_development_acceptance import RunState
        for skip in (True, False):
            with self.subTest(skip=skip), tempfile.TemporaryDirectory() as directory:
                def stop(event):
                    if event.event_type == "EvaluationStarted" and event.payload.get("purpose") == "development":
                        raise RuntimeError("legacy seed evaluation started")
                fixture = Fixture(Path(directory), iterations=1, hook=stop,
                                  train_scores=[[int(skip)] * 3] * 2, dev_scores=[[0, 0, 0]] * 2)
                with self.assertRaisesRegex(RuntimeError, "legacy seed evaluation started"):
                    fixture.run()
                self.assertEqual(fixture.store.events_of_type("IterationStarted"), ())
                fixture.store.transition_hook = None
                fixture.policies = replace(fixture.policies, parent_selection_mode="event_triggered")
                try:
                    fixture.run()
                except ValueError as error:
                    self.fail(f"Valid in-flight seed evaluation must survive policy enablement: {error}")
                state = RunState.replay(fixture.store.events()).parent_selection
                self.assertEqual(state.effective_iteration, 0)
                self.assertEqual(state.invalid_evaluations, set())
                self.assertEqual(state.outcomes, {0: "skipped" if skip else "incumbent_patch_failure"})
                self.assertEqual(state.failure_count, 0 if skip else 1)

    def test_explicit_request_reaches_selection_and_rejects_late_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), iterations=1)
            engine = AutoSaddlerEngine(store=fixture.store, scenario=fixture.scenario,
                                      provider=fixture.provider, policies=fixture.policies)
            def request(event):
                if event.event_type == "ParentSelectionPolicyEnabled":
                    engine.request_parent_selection(0, kind="branch", rationale="predeclared branch",
                                                    origin="experiment_plan")
            fixture.store.transition_hook = request
            engine.run()
            context = next(context for kind, context in fixture.prompts.contexts if kind == "evolve")
            self.assertEqual(context["parent_selection_requests"], [{"iteration": 0, "kind": "branch",
                "rationale": "predeclared branch", "origin": "experiment_plan"}])
            with self.assertRaisesRegex(ValueError, "undecided"):
                engine.request_parent_selection(0, kind="composition", rationale="too late")

    def test_completed_budget_noop_after_session_failure_counts_once_in_engine(self):
        from test_development_acceptance import Cost, RunState, SessionResult
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), iterations=1)
            original_run = fixture.provider.run
            attempts = 0

            async def budget_noop(request):
                nonlocal attempts
                if request.spec.kind != "diagnose_patch":
                    return await original_run(request)
                attempts += 1
                if attempts == 1:
                    raise TimeoutError("interrupted editing session")
                return SessionResult("completed", {"updates": {}}, "budget exhausted", (), (), Cost())

            fixture.provider.run = budget_noop
            fixture.run()
            state = RunState.replay(fixture.store.events()).parent_selection
            self.assertEqual(state.outcomes, {0: "incumbent_patch_failure"})
            self.assertEqual(state.failure_count, 1)
            self.assertEqual(len(fixture.store.events_of_type("SessionFailed")), 1)

    def test_artifact_recovered_patch_counts_once_without_terminal_context(self):
        from test_development_acceptance import Cost, RunState, SessionResult
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(Path(directory), iterations=1)
            original_run = fixture.provider.run
            original_append = fixture.store.append

            async def budget_noop(request):
                if request.spec.kind == "diagnose_patch":
                    return SessionResult("completed", {"updates": {}}, "budget exhausted", (), (), Cost())
                return await original_run(request)

            def crash_before_terminal(event_type, operation_id, payload):
                if event_type == "SessionCompleted" and payload.get("stage") == "proposal.patch":
                    raise RuntimeError("crash after result artifact but before terminal event")
                return original_append(event_type, operation_id, payload)

            fixture.provider.run = budget_noop
            fixture.store.append = crash_before_terminal
            with self.assertRaisesRegex(RuntimeError, "crash after result artifact"):
                fixture.run()
            fixture.store.append = original_append
            fixture.run()
            fixture.run()
            state = RunState.replay(fixture.store.events()).parent_selection
            recovered = [event for event in fixture.store.events_of_type("SessionCompleted")
                         if event.payload.get("recovered_from_result_artifact")]
            self.assertEqual(len(recovered), 1)
            self.assertEqual(state.outcomes, {0: "incumbent_patch_failure"})
            self.assertEqual(state.failure_count, 1)
            legacy = tuple(replace(event, payload={key: value for key, value in event.payload.items()
                                                  if key not in ("stage", "iteration")})
                           if event == recovered[0] else event for event in fixture.store.events())
            self.assertEqual(RunState.replay(legacy).parent_selection.failure_count, 1)

    def test_opt_in_skips_selection_until_fifth_completed_failure(self):
        self.assertIn("parent_selection_mode", PolicyBundle.__dataclass_fields__)
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), iterations=7,
                              train_scores=[[0, 0, 0]] * 8, dev_scores=[[0, 0, 0]] * 8)
            fixture.policies = replace(fixture.policies, parent_selection_mode="event_triggered")
            fixture.run()
            selection = [event.payload["iteration"] for event in fixture.store.events_of_type("SessionStarted")
                         if event.payload.get("stage") == "proposal.selection"]
            self.assertEqual(selection, [5])
            decisions = fixture.store.events_of_type("ParentSelectionDecided")
            self.assertEqual([event.payload["action"] for event in decisions],
                             ["incumbent"] * 5 + ["evolve", "incumbent"])
            self.assertEqual([event.payload["parent_selection_outcome"]
                              for event in fixture.store.events_of_type("IterationCompleted")],
                             ["incumbent_patch_failure"] * 7)

    def test_legacy_default_keeps_every_case_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), iterations=2, dev_scores=[[1, 0, 0]] * 3)
            fixture.run()
            self.assertEqual(sum(kind == "evolve" for kind, _ in fixture.prompts.contexts), 2)
            self.assertEqual(fixture.store.events_of_type("ParentSelectionPolicyEnabled"), ())


if __name__ == "__main__":
    unittest.main()
