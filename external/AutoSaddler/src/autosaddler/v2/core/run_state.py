from __future__ import annotations

from dataclasses import dataclass, field

from autosaddler.v2.core.domain import Candidate, Evaluation
from autosaddler.v2.core.events import RunEvent, TRAINING_PROTECTION_SCHEMA_VERSION, operation_id
from autosaddler.v2.core.parent_selection import ParentSelectionState
from autosaddler.v2.core.policies import (
    development_improvement_verdict, evaluation_evaluator_fingerprint, training_protection_decision,
    full_development_prompt_count, validate_development_prompt_regression, validate_initial_protection,
    validate_history_policy, history_acceptance_verdict, CoverageSafeMatchedValidStrictImprovement,
    TrainingProtectionDecision, validate_initial_protection_order, extend_protection_history,
)
from autosaddler.v2.core.serde import candidate_from, evaluation_from, record


@dataclass(frozen=True, slots=True)
class RunState:
    candidates: dict[str, Candidate]
    accepted_candidate_ids: tuple[str, ...]
    evaluations: dict[str, Evaluation]
    pending_obligations: dict[str, dict[str, object]]
    attempted_rollouts: int
    selected_candidate_id: str | None
    optimization_completed: bool
    run_completed: bool
    accepted_development_evaluations: dict[str, Evaluation] = field(default_factory=dict)
    current_accepted_candidate_id: str | None = None
    protected_case_ids: tuple[str, ...] = ()
    protection_history_case_ids: tuple[str, ...] = ()
    training_evaluator_fingerprint: str | None = None
    initial_protection_verified: bool = True
    parent_selection: ParentSelectionState = field(default_factory=ParentSelectionState)

    @classmethod
    def replay(cls, events: tuple[RunEvent, ...]) -> "RunState":
        candidates: dict[str, Candidate] = {}
        accepted: list[str] = []
        evaluations: dict[str, Evaluation] = {}
        obligations: dict[str, dict[str, object]] = {}
        selected: str | None = None
        optimization_completed = False
        run_completed = False
        require_development_improvement = False
        development_case_ids: tuple[str, ...] = ()
        repetitions = 1
        evaluations_by_id: dict[str, Evaluation] = {}
        training_decisions: dict[str, RunEvent] = {}
        development_decisions: dict[tuple[object, object], bool] = {}
        development_evaluations: dict[tuple[object, object], Evaluation | None] = {}
        accepted_development: dict[str, Evaluation] = {}
        current_accepted: str | None = None
        require_training_protection = False
        training_case_ids: tuple[str, ...] = ()
        protected_case_ids: tuple[str, ...] = ()
        protection_history_case_ids: tuple[str, ...] = ()
        initial_protected_case_order: tuple[str, ...] = ()
        window_size: int | None = None
        batches: dict[object, tuple[str, ...]] = {}
        frozen_protection: dict[object, RunEvent] = {}
        protection_decisions: dict[str, RunEvent] = {}
        compositions: set[tuple[object, str]] = set()
        evaluator_fingerprint: str | None = None
        development_max_prompt_regression: int | None = None
        initial_protected_case_ids: tuple[str, ...] = ()
        initial_protection_evaluation_id: str | None = None
        initial_protection_verified = True
        history_only = False
        max_history_failures = 0
        protect_skipped = False
        history_decisions: dict[tuple[object, object], bool] = {}
        passed_skip_iterations: set[int] = set()
        for event in events:
            if not initial_protection_verified and event.event_type in {
                "IterationStarted", "BatchSampled", "TrainingProtectionFrozen", "SessionStarted",
                "BestCandidateSelected", "OptimizationCompleted", "RunCompleted",
            }:
                raise ValueError("Declared initial protection requires validated pinned seed evidence before work")
            if event.event_type == "RunStarted":
                seed_value = event.payload.get("seed_candidate")
                seed = candidate_from(seed_value)
                candidates[seed.candidate_id] = seed
                accepted.append(seed.candidate_id)
                current_accepted = seed.candidate_id
                require_development_improvement = event.payload.get("require_development_improvement") is True
                development_max_prompt_regression = event.payload.get("development_max_prompt_regression")
                validate_development_prompt_regression(
                    development_max_prompt_regression, enabled=require_development_improvement,
                )
                require_training_protection = event.payload.get("require_training_protection") is True
                history_only = event.payload.get("history_only_acceptance", False)
                max_history_failures = event.payload.get("training_protection_max_failures", 0)
                protect_skipped = event.payload.get("protect_skipped_cases", False)
                window_size = event.payload.get("training_protection_window_size")
                validate_history_policy(enabled=history_only, max_failures=max_history_failures,
                    protect_skipped=protect_skipped, training_protection=require_training_protection,
                    development_gate=require_development_improvement, window_size=window_size)
                if history_only:
                    repetitions = event.payload.get("evaluation_repetitions")
                    if type(repetitions) is not int or repetitions != 1:
                        raise ValueError("History-only acceptance requires one official repetition")
                if require_training_protection:
                    if (not (require_development_improvement or history_only) or
                            event.payload.get("training_protection_schema_version") != TRAINING_PROTECTION_SCHEMA_VERSION):
                        raise ValueError("Training protection requires a supported development acceptance protocol")
                    training_case_ids = _case_ids(event.payload.get("training_case_ids"), allow_empty=False)
                if require_development_improvement:
                    ids = event.payload.get("development_case_ids")
                    repetitions = event.payload.get("evaluation_repetitions")
                    if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)
                            or len(set(ids)) != len(ids)):
                        raise ValueError("Development acceptance requires configured development case IDs")
                    if type(repetitions) is not int or repetitions < 1:
                        raise ValueError("Development acceptance requires configured repetitions")
                    development_case_ids = tuple(ids)
                    if development_max_prompt_regression is not None and repetitions != 1:
                        raise ValueError("Development prompt regression policy requires exactly one repetition")
                initial_protected_case_ids = _case_ids(
                    event.payload.get("initial_protected_case_ids", []), allow_empty=True,
                )
                initial_protection_evaluation_id = event.payload.get("initial_protection_evaluation_id")
                validate_initial_protection(
                    initial_protected_case_ids, initial_protection_evaluation_id,
                    training_case_ids=training_case_ids, enabled=require_training_protection,
                )
                initial_protected_case_order = _case_ids(event.payload.get("initial_protected_case_order", []), allow_empty=True)
                validate_initial_protection_order(initial_protected_case_order, initial_protected_case_ids, window_size)
                initial_protection_verified = not initial_protected_case_ids
            elif event.event_type == "CandidateFinalized":
                candidate = candidate_from(event.payload.get("candidate"))
                if require_training_protection and event.payload.get("kind") == "composition":
                    if not candidate.parent_ids or not set(candidate.parent_ids) <= set(accepted):
                        raise ValueError("Training protection composition requires accepted parents")
                    compositions.add((event.payload.get("iteration"), candidate.candidate_id))
                candidates[candidate.candidate_id] = candidate
            elif event.event_type == "BatchSampled":
                if require_training_protection:
                    batches[event.payload.get("iteration")] = _case_ids(event.payload.get("case_ids"), allow_empty=False)
            elif event.event_type == "EvaluationCompleted":
                evaluation = evaluation_from(event.payload.get("evaluation"))
                if history_only and evaluation.split == "development":
                    raise ValueError("History-only protocol forbids DEV evaluation")
                if require_training_protection:
                    fingerprint = evaluation_evaluator_fingerprint(evaluation)
                    if evaluator_fingerprint is not None and fingerprint != evaluator_fingerprint:
                        raise ValueError("Training protection evaluator fingerprint changed across evaluations")
                    evaluator_fingerprint = fingerprint
                evaluations[event.operation_id] = evaluation
                evaluations_by_id[evaluation.evaluation_id] = evaluation
                if evaluation.evaluation_id == initial_protection_evaluation_id:
                    if initial_protection_verified:
                        raise ValueError("Initial protection evidence cannot be replaced or applied twice")
                    decision = training_protection_decision(
                        evaluation, candidate_id=accepted[0], case_ids=initial_protected_case_ids,
                        repetitions=repetitions, iteration=0,
                    )
                    if not decision.accepted:
                        raise ValueError(f"Invalid initial protection evidence: {decision.reason}")
                    protection_history_case_ids, protected_case_ids = extend_protection_history(
                        (), initial_protected_case_ids if window_size is None else initial_protected_case_order, window_size)
                    initial_protection_verified = True
                if (require_development_improvement and evaluation.purpose == "development"
                        and evaluation.candidate_id == accepted[0]
                        and evaluation.candidate_id not in accepted_development):
                    if development_max_prompt_regression is not None:
                        full_development_prompt_count(evaluation, development_case_ids, repetitions)
                    accepted_development[evaluation.candidate_id] = evaluation
            elif event.event_type == "AcceptanceDecided":
                training_decisions[event.operation_id] = event
            elif event.event_type == "TrainingProtectionFrozen":
                payload = event.payload
                iteration = payload.get("iteration")
                targets = _case_ids(payload.get("target_case_ids"), allow_empty=False)
                protected = _case_ids(payload.get("protected_case_ids"), allow_empty=True)
                incumbent = accepted_development.get(current_accepted)
                if (not require_training_protection or iteration in frozen_protection
                        or payload.get("schema_version") != TRAINING_PROTECTION_SCHEMA_VERSION
                        or payload.get("transaction_id") != operation_id(event.run_id, "iteration", iteration, "repair")
                        or payload.get("incumbent_candidate_id") != current_accepted
                        or (not history_only and (incumbent is None
                            or payload.get("incumbent_development_evaluation_id") != incumbent.evaluation_id))
                        or (history_only and any(payload.get(key) != value for key, value in (
                            ("history_only_acceptance", True),
                            ("training_protection_max_failures", max_history_failures),
                            ("protect_skipped_cases", protect_skipped))))
                        or payload.get("working_parent_candidate_id") not in candidates
                        or (payload.get("working_parent_candidate_id") not in accepted
                            and (iteration, payload.get("working_parent_candidate_id")) not in compositions)
                        or len(targets) != 1 or targets != batches.get(iteration)
                        or not set(targets) <= set(training_case_ids) or protected != protected_case_ids):
                    raise ValueError("Invalid frozen training protection transaction")
                if window_size is not None and (payload.get("training_protection_window_size") != window_size
                        or tuple(payload.get("protection_history_case_ids", ())) != protection_history_case_ids):
                    raise ValueError("Frozen protection history or window changed")
                frozen_protection[iteration] = event
            elif event.event_type == "TrainingProtectionDecided":
                payload = event.payload
                iteration = payload.get("iteration")
                frozen = frozen_protection.get(iteration)
                evaluation_id = payload.get("evaluation_id")
                evaluation = evaluations_by_id.get(evaluation_id)
                if (not require_training_protection or frozen is None
                        or payload.get("transaction_id") != frozen.payload.get("transaction_id")
                        or payload.get("incumbent_candidate_id") != current_accepted
                        or payload.get("incumbent_candidate_id") != frozen.payload.get("incumbent_candidate_id")
                        or payload.get("candidate_id") not in candidates
                        or (evaluation_id is not None and evaluation is None)):
                    raise ValueError("Invalid training protection decision evidence")
                required = tuple(sorted(set(frozen.payload["protected_case_ids"]) | set(frozen.payload["target_case_ids"])))
                decision = training_protection_decision(
                    evaluation, candidate_id=payload["candidate_id"], case_ids=required,
                    repetitions=repetitions, iteration=iteration,
                    target_case_ids=tuple(frozen.payload["target_case_ids"]) if history_only else (),
                    max_failures=max_history_failures,
                )
                if payload.get("accepted") != decision.accepted or payload.get("reason") != decision.reason:
                    raise ValueError("Recorded training protection decision disagrees with evaluation evidence")
                protection_decisions[event.operation_id] = event
            elif event.event_type == "HistoricalCasePassed":
                payload = event.payload
                iteration = payload.get("iteration")
                evaluation = evaluations_by_id.get(payload.get("evaluation_id"))
                targets = batches.get(iteration)
                if (not history_only or not protect_skipped or iteration in passed_skip_iterations
                        or payload.get("candidate_id") != current_accepted or evaluation is None
                        or evaluation.candidate_id != current_accepted or evaluation.iteration != iteration
                        or evaluation.purpose != "train_before" or evaluation.split != "train"
                        or targets is None or evaluation.requested_case_ids != targets
                        or tuple(payload.get("case_ids", ())) != targets
                        or len(evaluation.observations) != len(targets)
                        or {row.case_id for row in evaluation.observations} != set(targets)
                        or any(not row.is_valid or row.disposition != "success" or row.score != 1.0
                               for row in evaluation.observations)):
                    raise ValueError("Historical skip requires complete official incumbent pass evidence")
                protection_history_case_ids, protected_case_ids = extend_protection_history(
                    protection_history_case_ids, targets, window_size)
                passed_skip_iterations.add(iteration)
            elif event.event_type == "HistoryAcceptanceDecided":
                payload = event.payload
                iteration, candidate_id = payload.get("iteration"), payload.get("candidate_id")
                frozen = frozen_protection.get(iteration)
                training = training_decisions.get(payload.get("train_acceptance_operation_id"))
                protection = protection_decisions.get(payload.get("training_protection_operation_id"))
                before = evaluations_by_id.get(payload.get("train_before_evaluation_id"))
                after = evaluations_by_id.get(payload.get("train_after_evaluation_id"))
                adoption = payload.get("adopt_existing_parent") is True
                if (not history_only or frozen is None or training is None or protection is None
                        or payload.get("incumbent_candidate_id") != current_accepted
                        or frozen.payload.get("incumbent_candidate_id") != current_accepted
                        or protection.payload.get("candidate_id") != candidate_id
                        or protection.payload.get("iteration") != iteration
                        or training.payload.get("child_candidate_id") != candidate_id
                        or training.payload.get("iteration") != iteration
                        or before is None or after is None
                        or before.purpose != "train_before" or after.purpose != "train_after"
                        or before.iteration != iteration or after.iteration != iteration
                        or after.candidate_id != candidate_id
                        or after.requested_case_ids != tuple(frozen.payload["target_case_ids"])
                        or before.candidate_id != (current_accepted if adoption else frozen.payload["working_parent_candidate_id"])
                        or training.payload.get("parent_candidate_id") != before.candidate_id
                        or (adoption and candidate_id != frozen.payload["working_parent_candidate_id"])):
                    raise ValueError("History acceptance requires matching frozen, target and protection evidence")
                target_verdict = CoverageSafeMatchedValidStrictImprovement().compare(before, after)
                if training.payload.get("verdict") != record(target_verdict):
                    raise ValueError("History training verdict disagrees with complete target evidence")
                verdict = history_acceptance_verdict(target_verdict, TrainingProtectionDecision(
                    protection.payload["accepted"], protection.payload["reason"]))
                if payload.get("verdict") != record(verdict):
                    raise ValueError("History acceptance verdict disagrees with evidence")
                history_decisions[(iteration, candidate_id)] = verdict.accepted
            elif event.event_type == "DevelopmentAcceptanceDecided" and require_development_improvement:
                payload = event.payload
                candidate_id = payload.get("candidate_id")
                incumbent_id = payload.get("incumbent_candidate_id")
                training = training_decisions.get(payload.get("train_acceptance_operation_id"))
                incumbent = evaluations_by_id.get(payload.get("incumbent_evaluation_id"))
                child_evaluation_id = payload.get("candidate_evaluation_id")
                child = evaluations_by_id.get(child_evaluation_id)
                accepted_incumbent = accepted_development.get(incumbent_id)
                if (candidate_id not in candidates or incumbent_id != current_accepted
                        or incumbent is None or incumbent.candidate_id != incumbent_id
                        or accepted_incumbent is None
                        or incumbent.evaluation_id != accepted_incumbent.evaluation_id
                        or training is None or training.payload.get("child_candidate_id") != candidate_id
                        or training.payload.get("iteration") != payload.get("iteration")):
                    raise ValueError("Invalid development acceptance checkpoint or training evidence")
                training_verdict = training.payload.get("verdict")
                if not isinstance(training_verdict, dict):
                    raise ValueError("Invalid development acceptance training verdict")
                training_accepted = training_verdict.get("accepted") is True
                protection_passed = True
                if require_training_protection:
                    frozen = frozen_protection.get(payload.get("iteration"))
                    protection = protection_decisions.get(payload.get("training_protection_operation_id"))
                    if (frozen is None or protection is None
                            or protection.payload.get("iteration") != payload.get("iteration")
                            or protection.payload.get("candidate_id") != candidate_id
                            or protection.payload.get("incumbent_candidate_id") != incumbent_id
                            or frozen.payload.get("incumbent_candidate_id") != incumbent_id
                            or training.payload.get("parent_candidate_id") != frozen.payload.get("working_parent_candidate_id")):
                        raise ValueError("Development acceptance requires matching training protection evidence")
                    protection_passed = protection.payload.get("accepted") is True
                if training_accepted and protection_passed:
                    if (child is None or child.candidate_id != candidate_id
                            or child.iteration != payload.get("iteration")):
                        raise ValueError("Missing development acceptance evaluation evidence")
                elif child_evaluation_id is not None:
                    raise ValueError("Development acceptance cannot bypass the training gates")
                verdict = development_improvement_verdict(
                    incumbent, child, case_ids=development_case_ids, repetitions=repetitions,
                    development_max_prompt_regression=development_max_prompt_regression,
                    prerequisite_failure=("training protection failed; DEV skipped"
                        if training_accepted and not protection_passed else None),
                )
                if payload.get("verdict") != record(verdict):
                    raise ValueError("Recorded development acceptance verdict disagrees with evaluation evidence")
                development_decisions[(payload.get("iteration"), candidate_id)] = verdict.accepted
                development_evaluations[(payload.get("iteration"), candidate_id)] = child
            elif event.event_type == "EvolutionRecorded":
                candidate_id = event.payload.get("candidate_id")
                is_accepted = event.payload.get("accepted") is True
                if history_only and history_decisions.get((event.payload.get("iteration"), candidate_id)) != is_accepted:
                    raise ValueError("EvolutionRecorded requires matching history acceptance evidence")
                if require_development_improvement:
                    decision_key = (event.payload.get("iteration"), candidate_id)
                    if (decision_key not in development_decisions
                            or development_decisions[decision_key] != is_accepted):
                        raise ValueError("EvolutionRecorded requires matching development acceptance evidence")
                if is_accepted and isinstance(candidate_id, str) and candidate_id not in accepted:
                    accepted.append(candidate_id)
                if is_accepted and isinstance(candidate_id, str):
                    if require_training_protection:
                        frozen = frozen_protection[event.payload.get("iteration")]
                        after = evaluations_by_id.get(event.payload.get("train_after_evaluation_id"))
                        targets = tuple(frozen.payload["target_case_ids"])
                        if (after is None or after.candidate_id != candidate_id or after.purpose != "train_after"
                                or after.iteration != event.payload.get("iteration")
                                or after.requested_case_ids != targets
                                or {(row.case_id, row.repetition) for row in after.observations}
                                    != {(case_id, repetition) for case_id in targets for repetition in range(repetitions)}
                                or any(not row.is_valid or row.disposition != "success" or row.score != 1.0
                                       for row in after.observations)):
                            raise ValueError("Accepted training protection requires complete target train-after evidence")
                        protection_history_case_ids, protected_case_ids = extend_protection_history(
                            protection_history_case_ids, targets, window_size)
                    current_accepted = candidate_id
                    if require_development_improvement:
                        development = development_evaluations[decision_key]
                        assert development is not None
                        accepted_development[candidate_id] = development
            elif event.event_type == "DeferredWorkScheduled":
                obligation_id = event.payload.get("obligation_id")
                if not isinstance(obligation_id, str):
                    raise TypeError("DeferredWorkScheduled requires obligation_id")
                obligations[obligation_id] = dict(event.payload)
            elif event.event_type in {"DeferredWorkCompleted", "DeferredWorkAbandoned"}:
                obligation_id = event.payload.get("obligation_id")
                if isinstance(obligation_id, str):
                    obligations.pop(obligation_id, None)
            elif event.event_type == "BestCandidateSelected":
                candidate_id = event.payload.get("candidate_id")
                if not isinstance(candidate_id, str):
                    raise TypeError("BestCandidateSelected requires candidate_id")
                if history_only and (candidate_id != current_accepted
                        or tuple(event.payload.get("protected_case_ids", ())) != protected_case_ids
                        or event.payload.get("development_aggregate") is not None):
                    raise ValueError("History-only final selection must retain the certified incumbent and history")
                if window_size is not None and (event.payload.get("training_protection_window_size") != window_size
                        or tuple(event.payload.get("protection_history_case_ids", ())) != protection_history_case_ids):
                    raise ValueError("Final protection history or window changed")
                if require_development_improvement and candidate_id not in accepted:
                    raise ValueError("Best candidate must pass development acceptance")
                if development_max_prompt_regression is not None:
                    incumbent = accepted_development.get(current_accepted)
                    if (candidate_id != current_accepted or incumbent is None
                            or event.payload.get("evaluation_id") != incumbent.evaluation_id
                            or event.payload.get("development_aggregate") != incumbent.aggregate_score):
                        raise ValueError("Best candidate must be the current accepted incumbent and its DEV receipt")
                selected = candidate_id
            elif event.event_type == "OptimizationCompleted":
                if history_only and (selected != current_accepted or event.payload.get("candidate_id") != current_accepted):
                    raise ValueError("History-only optimization must finalize the incumbent")
                if development_max_prompt_regression is not None and (
                        selected != current_accepted or event.payload.get("candidate_id") != current_accepted):
                    raise ValueError("Optimization must finalize the current accepted incumbent")
                optimization_completed = True
            elif event.event_type in {"TestEvaluationStarted", "TestEvaluationCompleted"}:
                if development_max_prompt_regression is not None or history_only:
                    candidate_id = (evaluation_from(event.payload.get("evaluation")).candidate_id
                                    if event.event_type == "TestEvaluationCompleted"
                                    else event.payload.get("candidate_id"))
                    if not optimization_completed or selected != current_accepted or candidate_id != current_accepted:
                        raise ValueError("TEST must evaluate the current accepted incumbent after optimization")
            elif event.event_type == "RunCompleted":
                if history_only and (not optimization_completed or selected != current_accepted
                        or event.payload.get("selected_candidate_id") != current_accepted
                        or event.payload.get("development_score") is not None):
                    raise ValueError("History-only completion must report the incumbent without a DEV score")
                if development_max_prompt_regression is not None:
                    incumbent = accepted_development.get(current_accepted)
                    if (not optimization_completed or selected != current_accepted or incumbent is None
                            or event.payload.get("selected_candidate_id") != current_accepted
                            or event.payload.get("development_score") != incumbent.aggregate_score):
                        raise ValueError("Run completion must report the current accepted incumbent and its DEV receipt")
                run_completed = True
        return cls(
            candidates=candidates,
            accepted_candidate_ids=tuple(accepted),
            evaluations=evaluations,
            pending_obligations=obligations,
            attempted_rollouts=sum(1 for event in events if event.event_type == "EvaluationAttemptStarted"),
            selected_candidate_id=selected,
            optimization_completed=optimization_completed,
            run_completed=run_completed,
            accepted_development_evaluations=accepted_development,
            current_accepted_candidate_id=current_accepted,
            protected_case_ids=protected_case_ids,
            protection_history_case_ids=protection_history_case_ids,
            training_evaluator_fingerprint=evaluator_fingerprint,
            initial_protection_verified=initial_protection_verified,
            parent_selection=ParentSelectionState.replay(events),
        )


def _case_ids(value: object, *, allow_empty: bool) -> tuple[str, ...]:
    if (not isinstance(value, list) or (not value and not allow_empty)
            or any(not isinstance(item, str) or not item for item in value)
            or len(set(value)) != len(value)):
        raise ValueError("Training protection requires unique case IDs")
    return tuple(value)
