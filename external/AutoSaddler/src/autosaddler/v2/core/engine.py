from __future__ import annotations

import asyncio
import shutil
import time
from uuid import uuid4
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from autosaddler.v2.core.attempts import EventEvaluationAttemptSink
from autosaddler.v2.core.domain import (
    ArtifactRef,
    Candidate,
    Case,
    Evaluation,
    FatalSessionError,
    JsonValue,
    PatchVerdict,
    canonical_json,
    sha256_digest,
)
from autosaddler.v2.core.events import (
    ITERATION_COMPLETION_SCHEMA_VERSION, TRAINING_PROTECTION_SCHEMA_VERSION, operation_id,
)
from autosaddler.v2.core.metrics import EventModelUsageSink
from autosaddler.v2.core.parent_selection import PARENT_SELECTION_SCHEMA_VERSION
from autosaddler.v2.core.policies import (
    DevelopmentDecision, PolicyBundle, development_improvement_verdict, full_development_score,
    training_protection_decision,
    evaluation_evaluator_fingerprint,
    full_development_prompt_count, validate_initial_protection,
    history_acceptance_verdict, TrainingProtectionDecision,
    CoverageSafeMatchedValidStrictImprovement,
)
from autosaddler.v2.core.ports import (
    AgentProvider,
    CompositionPlan,
    EvaluationContext,
    MutationContext,
    MutationOutcome,
    MutationSession,
    ScenarioComponents,
    WorkspaceDelta,
)
from autosaddler.v2.core.run_state import RunState
from autosaddler.v2.core.serde import candidate_from, evaluation_from, record, session_result_from
from autosaddler.v2.prompting.models import (
    SessionRequest,
    SessionResult,
    SessionSpec,
    Usage,
    session_output_validation_error,
)
from autosaddler.v2.storage.local import LocalRunStore


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    run_id: str
    selected_candidate_id: str
    development_score: float | None
    iterations: int
    test_score: float | None = None


class SessionRetriesExhausted(RuntimeError):
    pass


class AutoSaddlerEngine:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        scenario: ScenarioComponents,
        provider: AgentProvider,
        policies: PolicyBundle,
        diagnosis_patch_timeout_seconds: float = 30.0,
        selection_timeout_seconds: float | None = None,
        reflection_timeout_seconds: float | None = None,
        session_retries: int = 2,
        session_retry_backoff_seconds: float = 0.0,
        initial_protected_case_ids: tuple[str, ...] = (),
        initial_protected_case_order: tuple[str, ...] = (),
        initial_protection_evaluation_id: str | None = None,
    ) -> None:
        if session_retries < 0:
            raise ValueError("Session retries cannot be negative")
        if session_retry_backoff_seconds < 0:
            raise ValueError("Session retry backoff cannot be negative")
        self.store = store
        self.scenario = scenario
        self.provider = provider
        self.policies = policies
        if policies.history_only_acceptance:
            if scenario.development_cases or scenario.evaluation_repetitions != 1:
                raise ValueError("History-only acceptance requires empty DEV and one official repetition")
        elif not scenario.development_cases:
            raise ValueError("DEV is required outside history-only acceptance")
        validate_initial_protection(
            initial_protected_case_ids, initial_protection_evaluation_id,
            training_case_ids=tuple(case.case_id for case in scenario.train_cases),
            enabled=policies.require_training_protection,
        )
        if policies.development_max_prompt_regression is not None and scenario.evaluation_repetitions != 1:
            raise ValueError("Development prompt regression policy requires exactly one repetition")
        from autosaddler.v2.core.policies import validate_initial_protection_order
        validate_initial_protection_order(initial_protected_case_order, initial_protected_case_ids,
                                          policies.training_protection_window_size)
        self.initial_protected_case_order = initial_protected_case_order
        self.initial_protected_case_ids = initial_protected_case_ids
        self.initial_protection_evaluation_id = initial_protection_evaluation_id
        self.diagnosis_patch_timeout_seconds = diagnosis_patch_timeout_seconds
        self.selection_timeout_seconds = selection_timeout_seconds or diagnosis_patch_timeout_seconds
        self.reflection_timeout_seconds = reflection_timeout_seconds or diagnosis_patch_timeout_seconds
        self.session_retries = session_retries
        self.session_retry_backoff_seconds = session_retry_backoff_seconds
        self.run_invocation_id = uuid4().hex
        self._iteration_started_at: dict[int, float] = {}

    def run(self) -> OptimizationResult:
        return asyncio.run(self.optimize())

    async def optimize(self) -> OptimizationResult:
        self._run_invocation_started_at = time.monotonic()
        try:
            return await self._optimize()
        except asyncio.CancelledError as error:
            self.store.append(
                "RunInterrupted",
                operation_id(self.store.run_id, "run", self.run_invocation_id, "interrupted"),
                {
                    "run_invocation_id": self.run_invocation_id,
                    "wall_seconds": self._run_wall_seconds(),
                    "error_type": type(error).__name__,
                },
            )
            raise
        except Exception as error:
            if self.store.transition_hook_error is error:
                raise
            self.store.append(
                "RunFailed",
                operation_id(self.store.run_id, "run", self.run_invocation_id, "failed"),
                {
                    "run_invocation_id": self.run_invocation_id,
                    "wall_seconds": self._run_wall_seconds(),
                    "error_type": type(error).__name__,
                    "error": str(error)[:2_000],
                },
            )
            raise
        finally:
            if self.policies.require_training_protection:
                self._restore_accepted_weights(RunState.replay(self.store.events()))

    async def _optimize(self) -> OptimizationResult:
        state = self._state()
        if self.policies.require_training_protection:
            self._restore_accepted_weights(state)
        if state.run_completed:
            return self._load_result()
        if state.candidates:
            self.store.validate_integrity()
            prior_sequence = self.store.events()[-1].sequence
            self.store.append(
                "RunResumed",
                operation_id(self.store.run_id, "resume", prior_sequence + 1),
                {"prior_sequence": prior_sequence, "run_invocation_id": self.run_invocation_id},
            )
            state = self._state()
        else:
            seed = self.scenario.harness_space.seed()
            self.store.append(
                "RunStarted",
                operation_id(self.store.run_id, "run", "start"),
                {
                    "scenario": {"name": self.scenario.name, "version": self.scenario.version},
                    "seed_candidate": record(seed),
                    "run_invocation_id": self.run_invocation_id,
                    **({"history_only_acceptance": True,
                        "training_protection_max_failures": self.policies.training_protection_max_failures,
                        "protect_skipped_cases": self.policies.protect_skipped_cases,
                        "evaluation_repetitions": self.scenario.evaluation_repetitions,
                    } if self.policies.history_only_acceptance else {}),
                    **({"training_protection_window_size": self.policies.training_protection_window_size,
                        "initial_protected_case_order": list(self.initial_protected_case_order)}
                       if self.policies.training_protection_window_size is not None else {}),
                    **({
                        "require_development_improvement": True,
                        "development_case_ids": [case.case_id for case in self.scenario.development_cases],
                        "evaluation_repetitions": self.scenario.evaluation_repetitions,
                        **({"development_max_prompt_regression": self.policies.development_max_prompt_regression}
                           if self.policies.development_max_prompt_regression is not None else {}),
                    } if self.policies.require_development_improvement else {}),
                    **({
                        "require_training_protection": True,
                        "training_protection_schema_version": TRAINING_PROTECTION_SCHEMA_VERSION,
                        "training_case_ids": [case.case_id for case in self.scenario.train_cases],
                        **({"initial_protected_case_ids": list(self.initial_protected_case_ids),
                            "initial_protection_evaluation_id": self.initial_protection_evaluation_id}
                           if self.initial_protected_case_ids else {}),
                    } if self.policies.require_training_protection else {}),
                },
            )
            state = self._state()

        self._ensure_parent_selection_protocol(state)
        if not state.initial_protection_verified and self.policies.history_only_acceptance:
            initial_operation = operation_id(self.store.run_id, "seed", "training-protection")
            if self.initial_protection_evaluation_id != sha256_digest(initial_operation):
                raise ValueError("Initial history evidence must pin the seed training-protection operation")
            by_id = {case.case_id: case for case in self.scenario.train_cases}
            await self._ensure_evaluation(logical_operation_id=initial_operation,
                candidate=state.candidates[state.accepted_candidate_ids[0]],
                cases=tuple(by_id[key] for key in self.initial_protected_case_ids),
                purpose="train_protection", iteration=0)
            state = self._state()
        if not state.initial_protection_verified:
            raise ValueError("Declared initial protection requires validated pinned seed evidence before work")
        seed_id = state.accepted_candidate_ids[0]
        seed = state.candidates[seed_id]
        seed_development = None if self.policies.history_only_acceptance else await self._ensure_evaluation(
            logical_operation_id=operation_id(self.store.run_id, "seed", "development"),
            candidate=seed,
            cases=self.scenario.development_cases,
            purpose="development",
            iteration=0,
        )
        if self.policies.require_development_improvement:
            if seed_development.candidate_id != seed_id:
                raise ValueError("Seed development evaluation belongs to a different candidate")
            full_development_score(
                seed_development, tuple(case.case_id for case in self.scenario.development_cases),
                self.scenario.evaluation_repetitions,
            )
            if self.policies.development_max_prompt_regression is not None:
                full_development_prompt_count(
                    seed_development, tuple(case.case_id for case in self.scenario.development_cases),
                    self.scenario.evaluation_repetitions,
                )

        completed_iteration_operations = {
            event.operation_id for event in self.store.events_of_type("IterationCompleted")
        }
        for iteration in range(self.policies.budget.max_iterations):
            # Resume past closed transactions before replaying their unchanged history.
            if operation_id(self.store.run_id, "iteration", iteration) in completed_iteration_operations:
                continue
            if iteration > 0:
                await self._drain_deferred()
            state = self._state()
            if not self.policies.budget.allows_iteration(
                iteration=iteration,
                attempted_rollouts=state.attempted_rollouts,
            ):
                break
            await self._run_iteration(iteration)

        await self._drain_deferred()
        state = self._state()
        if state.pending_obligations:
            raise RuntimeError("Optimization cannot complete with pending deferred work")
        finalization_started = time.monotonic()
        selected, development = self._select_best()
        best_operation = operation_id(self.store.run_id, "best-candidate")
        self.store.append(
            "BestCandidateSelected",
            best_operation,
            {
                "candidate_id": selected.candidate_id,
                "evaluation_id": development.evaluation_id if development else None,
                "development_aggregate": development.aggregate_score if development else None,
                **({"training_protection_window_size": self.policies.training_protection_window_size,
                    "protection_history_case_ids": list(state.protection_history_case_ids)}
                   if self.policies.training_protection_window_size is not None else {}),
                **({"protected_case_ids": list(state.protected_case_ids)}
                   if self.policies.history_only_acceptance else {}),
            },
        )
        optimization_operation = operation_id(self.store.run_id, "optimization", "complete")
        if self.store.find("OptimizationCompleted", optimization_operation) is None:
            self.store.append(
                "OptimizationCompleted",
                optimization_operation,
                {
                    "candidate_id": selected.candidate_id,
                    "wall_seconds": time.monotonic() - finalization_started,
                },
            )
        test_evaluation = await self._ensure_test_evaluation(candidate=selected) if self.scenario.test_cases else None
        result = OptimizationResult(
            run_id=self.store.run_id,
            selected_candidate_id=selected.candidate_id,
            development_score=_required_score(development) if development else None,
            iterations=len(self.store.events_of_type("IterationStarted")),
            test_score=test_evaluation.aggregate_score if test_evaluation is not None else None,
        )
        self.store.write_json("result.json", record(result), kind="optimization-result")
        self.store.append(
            "RunCompleted",
            operation_id(self.store.run_id, "run", "complete"),
            {
                **record(result),
                "run_invocation_id": self.run_invocation_id,
                "wall_seconds": self._run_wall_seconds(),
            },
        )
        return result

    def _restore_accepted_weights(self, state: RunState) -> None:
        """Transient parents/trials never survive an interrupted repair run."""
        checkout = getattr(self.scenario.harness_space, "checkout", None)
        if state.current_accepted_candidate_id is not None and callable(checkout):
            checkout(state.current_accepted_candidate_id)

    def _ensure_parent_selection_protocol(self, state: RunState) -> None:
        if self.policies.parent_selection_mode == "every_case" or state.parent_selection.mode is not None:
            return
        boundary = 1 + max((event.payload["iteration"]
                            for event in self.store.events_of_type("IterationStarted")), default=-1)
        self.store.append("ParentSelectionPolicyEnabled",
                          operation_id(self.store.run_id, "parent-selection", "enable"), {
            "schema_version": PARENT_SELECTION_SCHEMA_VERSION,
            "mode": self.policies.parent_selection_mode,
            "failure_threshold": self.policies.parent_selection_failure_threshold,
            "effective_iteration": boundary,
            "accepted_candidate_ids": list(state.accepted_candidate_ids),
            "incumbent_candidate_id": state.current_accepted_candidate_id,
        })

    def request_parent_selection(
        self, iteration: int, *, kind: str, rationale: str, origin: str = "operator",
    ) -> None:
        """Persist an explicit future branch/composition request on an enabled run."""
        state = self._state().parent_selection
        if (state.mode != "event_triggered" or type(iteration) is not int or not state.active(iteration)
                or iteration in state.decisions or iteration in state.outcomes
                or kind not in ("branch", "composition")
                or any(not isinstance(value, str) or not value.strip() for value in (rationale, origin))):
            raise ValueError("Explicit parent selection requires an enabled, undecided iteration")
        self.store.append("ParentSelectionRequested",
                          operation_id(self.store.run_id, "iteration", iteration, "parent-request", kind), {
            "iteration": iteration, "kind": kind, "rationale": rationale, "origin": origin,
        })

    async def _parent_selection_plan(
        self, iteration: int, state: RunState, case_ids: tuple[str, ...],
    ) -> CompositionPlan:
        schedule = state.parent_selection
        decision = None
        allowed = state.accepted_candidate_ids
        if schedule.active(iteration):
            decision = schedule.decisions.get(iteration)
            if decision is None:
                decision = schedule.decision(iteration)
                self.store.append("ParentSelectionDecided",
                                  operation_id(self.store.run_id, "iteration", iteration, "parent-selection"),
                                  decision)
            allowed = tuple(decision["eligible_candidate_ids"])
            if decision["action"] == "incumbent":
                return CompositionPlan(parents=(decision["incumbent_candidate_id"],), selections={},
                                       overrides={}, rationale="Persisted incumbent parent selection.")
        component_source_options: dict[str, list[str]] = {}
        for candidate_id in allowed:
            change = state.candidates[candidate_id].change
            if change is not None:
                for unit in change.changed_units:
                    component_source_options.setdefault(unit, []).append(candidate_id)
        context = {
            "iteration": iteration,
            "candidate_ids": list(allowed),
            "component_source_options": component_source_options,
            "train_case_ids": list(case_ids),
        }
        if decision is not None:
            context["parent_selection_decision"] = decision
            context["parent_selection_requests"] = [dict(event.payload)
                                                    for event in schedule.requests.get(iteration, [])]
        evolve_spec = self.scenario.prompt_pack.session("evolve", context)
        evolve = await self._ensure_session(
            logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "evolve"),
            spec=evolve_spec,
            source_workspace=None,
            result_validator=lambda result: _selection_failure_reason(result, allowed),
            metrics_context={"stage": "proposal.selection", "iteration": iteration},
        )
        return _selection_plan(evolve, allowed)

    async def _run_iteration(self, iteration: int) -> None:
        iteration_operation = operation_id(self.store.run_id, "iteration", iteration)
        if self.store.find("IterationCompleted", iteration_operation) is not None:
            return
        self._iteration_started_at[iteration] = time.monotonic()
        self.store.append("IterationStarted", iteration_operation, {"iteration": iteration})

        batch_operation = operation_id(self.store.run_id, "iteration", iteration, "batch")
        batch_event = self.store.find("BatchSampled", batch_operation)
        if batch_event is None:
            selection = self.policies.task_selection.select(self.scenario.train_cases, iteration)
            batch_event = self.store.append(
                "BatchSampled",
                batch_operation,
                {
                    "iteration": iteration,
                    "case_ids": list(selection.case_ids),
                    "provenance": selection.provenance,
                },
            )
        case_ids = _string_list(batch_event.payload.get("case_ids"), "sampled case_ids")
        if self.policies.require_training_protection and len(case_ids) != 1:
            raise ValueError("Training protection requires exactly one new target case per iteration")
        cases_by_id = {case.case_id: case for case in self.scenario.train_cases}
        cases = tuple(cases_by_id[case_id] for case_id in case_ids)

        state = self._state()
        selection_plan = await self._parent_selection_plan(iteration, state, case_ids)
        selected_parent = state.candidates[selection_plan.parents[0]]
        if selection_plan.selections:
            composition_operation = operation_id(self.store.run_id, "iteration", iteration, "composition")
            composition_event = self.store.find("CandidateFinalized", composition_operation)
            if composition_event is None:
                composed = self.scenario.harness_space.compose(selection_plan)
                parent = state.candidates.get(composed.candidate_id, composed)
                self.store.append(
                    "CandidateFinalized",
                    composition_operation,
                    {"iteration": iteration, "kind": "composition", "candidate": record(parent)},
                )
            else:
                parent = candidate_from(composition_event.payload.get("candidate"))
        else:
            parent = selected_parent
        repair_transaction = None
        if self.policies.require_training_protection:
            freeze_operation = operation_id(self.store.run_id, "iteration", iteration, "training-protection-freeze")
            frozen = self.store.find("TrainingProtectionFrozen", freeze_operation)
            if frozen is None:
                frozen_state = self._state()
                incumbent_id = frozen_state.current_accepted_candidate_id
                frozen = self.store.append("TrainingProtectionFrozen", freeze_operation, {
                    "schema_version": TRAINING_PROTECTION_SCHEMA_VERSION,
                    "transaction_id": operation_id(self.store.run_id, "iteration", iteration, "repair"),
                    "iteration": iteration,
                    "incumbent_candidate_id": incumbent_id,
                    **({"history_only_acceptance": True,
                        "training_protection_max_failures": self.policies.training_protection_max_failures,
                        "protect_skipped_cases": self.policies.protect_skipped_cases,
                    } if self.policies.history_only_acceptance else {
                        "incumbent_development_evaluation_id":
                        frozen_state.accepted_development_evaluations[incumbent_id].evaluation_id}),
                    "working_parent_candidate_id": parent.candidate_id,
                    "target_case_ids": list(case_ids),
                    "protected_case_ids": list(frozen_state.protected_case_ids),
                    **({"training_protection_window_size": self.policies.training_protection_window_size,
                        "protection_history_case_ids": list(frozen_state.protection_history_case_ids)}
                       if self.policies.training_protection_window_size is not None else {}),
                })
            repair_transaction = dict(frozen.payload)
        parent_evaluation = await self._ensure_evaluation(
            logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "train-before"),
            candidate=parent,
            cases=cases,
            purpose="train_before",
            iteration=iteration,
        )
        if all(observation.disposition == "success" for observation in parent_evaluation.observations):
            if self.policies.history_only_acceptance:
                incumbent = self._state().candidates[repair_transaction["incumbent_candidate_id"]]
                incumbent_evaluation = parent_evaluation
                if incumbent.candidate_id != parent.candidate_id:
                    incumbent_evaluation = await self._ensure_evaluation(
                        logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "incumbent-train-before"),
                        candidate=incumbent, cases=cases, purpose="train_before", iteration=iteration)
                if any(row.disposition != "success" for row in incumbent_evaluation.observations):
                    await self._finalize_candidate_iteration(iteration=iteration, selected_parent=selected_parent,
                        parent=incumbent, child=parent, selection_plan=selection_plan, cases=cases,
                        case_ids=case_ids, repair_transaction=repair_transaction,
                        parent_evaluation=incumbent_evaluation, diagnosis=None,
                        patch_phase="existing-parent-adoption", adopt_existing_parent=True)
                    return
                if self.policies.protect_skipped_cases:
                    self.store.append("HistoricalCasePassed",
                        operation_id(self.store.run_id, "iteration", iteration, "historical-pass"), {
                            "iteration": iteration, "candidate_id": incumbent.candidate_id,
                            "evaluation_id": incumbent_evaluation.evaluation_id, "case_ids": list(case_ids),
                        })
            self._complete_iteration(
                iteration=iteration,
                resulting_candidate=selected_parent,
                evaluated_candidates=(parent,),
                accepted=False,
                outcome="no_training_failures",
                details={
                    "selection_parent_ids": list(selection_plan.parents),
                    "component_sources": dict(selection_plan.selections),
                },
            )
            return
        evidence = self.scenario.evidence_builder.build(parent_evaluation)

        diagnosis_spec = self.scenario.prompt_pack.session(
            "diagnose_patch",
            {
                "iteration": iteration,
                "candidate_ids": [parent.candidate_id],
                "train_case_ids": list(case_ids),
                "evidence": record(evidence),
                **({"repair_transaction": repair_transaction} if repair_transaction is not None else {}),
            },
        )
        mutation_context = MutationContext(
            iteration=iteration,
            patch_label=diagnosis_spec.mutation_label or "diagnosis-patch",
            evidence=evidence,
            workspace_root=self.store.run_dir / "workspaces" / f"iteration-{iteration:04d}-mutation",
        )
        mutation_session = self.scenario.harness_space.begin_mutation(parent, mutation_context)
        candidate_operation = operation_id(self.store.run_id, "iteration", iteration, "candidate")
        diagnosis_operation = operation_id(self.store.run_id, "iteration", iteration, "diagnose-patch")
        try:
            diagnosis = await self._ensure_session(
                logical_operation_id=diagnosis_operation,
                spec=diagnosis_spec,
                source_workspace=mutation_session.workspace,
                mutation_session=mutation_session,
                metrics_context={
                    "stage": "proposal.patch",
                    "iteration": iteration,
                    "candidate_id": parent.candidate_id,
                },
            )
        except SessionRetriesExhausted as error:
            reason = f"diagnosis session failed after retries: {error}"
            self._reject_mutation(
                candidate_operation=candidate_operation,
                iteration=iteration,
                parent_ids=selection_plan.parents,
                case_ids=case_ids,
                diagnosis_operation=operation_id(self.store.run_id, "iteration", iteration, "diagnose-patch"),
                reason=reason,
            )
            self._complete_rejected_iteration(
                iteration=iteration,
                resulting_parent=selected_parent,
                working_parent=parent,
                case_ids=case_ids,
                reason=reason,
            )
            return

        rejected = self.store.find("MutationRejected", candidate_operation)
        if rejected is not None:
            self._complete_rejected_iteration(
                iteration=iteration,
                resulting_parent=selected_parent,
                working_parent=parent,
                case_ids=case_ids,
                reason=str(rejected.payload.get("verification_failure", "mutation rejected")),
            )
            return
        finalized = self.store.find("CandidateFinalized", candidate_operation)
        if finalized is None:
            try:
                outcome = self._mutation_outcome(
                    logical_operation_id=diagnosis_operation,
                    result=diagnosis,
                )
                self.scenario.harness_space.apply_mutation(mutation_session, outcome)
                child = self.scenario.harness_space.finalize(mutation_session)
            except (FileNotFoundError, TypeError, ValueError) as error:
                reason = f"{type(error).__name__}: {error}"
                self._reject_mutation(
                    candidate_operation=candidate_operation,
                    iteration=iteration,
                    parent_ids=selection_plan.parents,
                    case_ids=case_ids,
                    diagnosis_operation=operation_id(self.store.run_id, "iteration", iteration, "diagnose-patch"),
                    reason=reason,
                )
                self._complete_rejected_iteration(
                    iteration=iteration,
                    resulting_parent=selected_parent,
                    working_parent=parent,
                    case_ids=case_ids,
                    reason=reason,
                )
                return
            self.store.append(
                "CandidateFinalized",
                candidate_operation,
                {"iteration": iteration, "candidate": record(child)},
            )
        else:
            child = candidate_from(finalized.payload.get("candidate"))

        await self._finalize_candidate_iteration(iteration=iteration, selected_parent=selected_parent,
            parent=parent, child=child, selection_plan=selection_plan, cases=cases, case_ids=case_ids,
            repair_transaction=repair_transaction, parent_evaluation=parent_evaluation,
            diagnosis=diagnosis, patch_phase=mutation_context.patch_label)

    async def _finalize_candidate_iteration(self, *, iteration, selected_parent, parent, child,
            selection_plan, cases, case_ids, repair_transaction, parent_evaluation,
            diagnosis, patch_phase, adopt_existing_parent=False):
        cases_by_id = {case.case_id: case for case in self.scenario.train_cases}
        child_evaluation = await self._ensure_evaluation(
            logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "train-after"),
            candidate=child,
            cases=cases,
            purpose="train_after",
            iteration=iteration,
        )
        acceptance_operation = operation_id(self.store.run_id, "iteration", iteration, "acceptance")
        acceptance_event = self.store.find("AcceptanceDecided", acceptance_operation)
        if acceptance_event is None:
            verdict = (CoverageSafeMatchedValidStrictImprovement().compare(parent_evaluation, child_evaluation)
                       if self.policies.history_only_acceptance
                       else self.policies.acceptance.compare(parent_evaluation, child_evaluation))
            acceptance_event = self.store.append(
                "AcceptanceDecided",
                acceptance_operation,
                {
                    "iteration": iteration,
                    "parent_candidate_id": parent.candidate_id,
                    "parent_ids": list(selection_plan.parents),
                    "child_candidate_id": child.candidate_id,
                    "verdict": record(verdict),
                },
            )
        verdict = _verdict(acceptance_event.payload.get("verdict"))
        minibatch_verdict = verdict

        protection_operation = None
        protection_passed = True
        if repair_transaction is not None:
            protection_operation = operation_id(self.store.run_id, "iteration", iteration, "training-protection-decision")
            protection_event = self.store.find("TrainingProtectionDecided", protection_operation)
            if protection_event is None:
                required_ids = tuple(sorted(set(repair_transaction["protected_case_ids"]) | set(case_ids)))
                protection_evaluation = None
                if minibatch_verdict.accepted:
                    protection_evaluation = await self._ensure_evaluation(
                        logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "training-protection"),
                        candidate=child, cases=tuple(cases_by_id[case_id] for case_id in required_ids),
                        purpose="train_protection", iteration=iteration,
                    )
                protection = training_protection_decision(
                    protection_evaluation, candidate_id=child.candidate_id, case_ids=required_ids,
                    repetitions=self.scenario.evaluation_repetitions, iteration=iteration,
                    target_case_ids=tuple(case_ids) if self.policies.history_only_acceptance else (),
                    max_failures=self.policies.training_protection_max_failures,
                )
                protection_event = self.store.append("TrainingProtectionDecided", protection_operation, {
                    "transaction_id": repair_transaction["transaction_id"],
                    "iteration": iteration,
                    "incumbent_candidate_id": repair_transaction["incumbent_candidate_id"],
                    "candidate_id": child.candidate_id,
                    "evaluation_id": protection_evaluation.evaluation_id if protection_evaluation else None,
                    **record(protection),
                })
            protection_passed = protection_event.payload["accepted"] is True

        development_evaluation = None
        if self.policies.history_only_acceptance:
            final_operation = operation_id(self.store.run_id, "iteration", iteration, "history-acceptance")
            final_event = self.store.find("HistoryAcceptanceDecided", final_operation)
            if final_event is None:
                verdict = history_acceptance_verdict(minibatch_verdict, TrainingProtectionDecision(
                    protection_event.payload["accepted"], protection_event.payload["reason"]))
                final_event = self.store.append("HistoryAcceptanceDecided", final_operation, {
                    "iteration": iteration, "incumbent_candidate_id": repair_transaction["incumbent_candidate_id"],
                    "candidate_id": child.candidate_id,
                    "train_acceptance_operation_id": acceptance_operation,
                    "training_protection_operation_id": protection_operation,
                    "train_before_evaluation_id": parent_evaluation.evaluation_id,
                    "train_after_evaluation_id": child_evaluation.evaluation_id,
                    "adopt_existing_parent": adopt_existing_parent,
                    "verdict": record(verdict),
                })
            verdict = _verdict(final_event.payload.get("verdict"))
        else:
            development_operation = operation_id(self.store.run_id, "iteration", iteration, "development-gate")
            development_event = self.store.find("DevelopmentGateDecided", development_operation)
            if development_event is None:
                decision = (DevelopmentDecision(verdict.accepted and protection_passed,
                            ("full DEV required after mini-batch improvement" if repair_transaction is None else
                             "full DEV required after training gates")
                            if protection_passed else "training protection failed; DEV skipped")
                            if self.policies.require_development_improvement
                            else self.policies.development.decide(verdict))
                development_event = self.store.append(
                    "DevelopmentGateDecided",
                    development_operation,
                    {
                        "iteration": iteration,
                        "candidate_id": child.candidate_id,
                        "evaluate": decision.evaluate,
                        "reason": decision.reason,
                    },
                )
            decision = DevelopmentDecision(
                evaluate=development_event.payload.get("evaluate") is True,
                reason=str(development_event.payload.get("reason", "")),
            )
            development_evaluation = None
            if decision.evaluate:
                development_evaluation = await self._ensure_evaluation(
                    logical_operation_id=operation_id(self.store.run_id, "iteration", iteration, "development"),
                    candidate=child,
                    cases=self.scenario.development_cases,
                    purpose="development",
                    iteration=iteration,
                )

            if self.policies.require_development_improvement:
                final_operation = operation_id(self.store.run_id, "iteration", iteration, "development-acceptance")
                final_event = self.store.find("DevelopmentAcceptanceDecided", final_operation)
                if final_event is None:
                    state = self._state()
                    incumbent_id = state.current_accepted_candidate_id
                    if repair_transaction is not None and incumbent_id != repair_transaction["incumbent_candidate_id"]:
                        raise ValueError("Training protection incumbent changed before acceptance")
                    incumbent_development = state.accepted_development_evaluations[incumbent_id]
                    if development_evaluation is not None and development_evaluation.candidate_id != child.candidate_id:
                        raise ValueError("Child development evaluation belongs to a different candidate")
                    verdict = development_improvement_verdict(
                        incumbent_development, development_evaluation if minibatch_verdict.accepted else None,
                        case_ids=tuple(case.case_id for case in self.scenario.development_cases),
                        repetitions=self.scenario.evaluation_repetitions,
                        development_max_prompt_regression=self.policies.development_max_prompt_regression,
                        prerequisite_failure=("training protection failed; DEV skipped"
                            if minibatch_verdict.accepted and not protection_passed else None),
                    )
                    final_event = self.store.append(
                        "DevelopmentAcceptanceDecided", final_operation,
                        {
                            "iteration": iteration,
                            "incumbent_candidate_id": incumbent_id,
                            "candidate_id": child.candidate_id,
                            "incumbent_evaluation_id": incumbent_development.evaluation_id,
                            "candidate_evaluation_id": development_evaluation.evaluation_id if development_evaluation else None,
                            "train_acceptance_operation_id": acceptance_operation,
                            **({"training_protection_operation_id": protection_operation}
                               if repair_transaction is not None else {}),
                            "verdict": record(verdict),
                        },
                    )
                verdict = _verdict(final_event.payload.get("verdict"))

        evolution_operation = operation_id(self.store.run_id, "iteration", iteration, "evolution")
        self.store.append(
            "EvolutionRecorded",
            evolution_operation,
            {
                "iteration": iteration,
                "candidate_id": child.candidate_id,
                "parent_ids": list(child.parent_ids),
                "accepted": verdict.accepted,
                "train_before_evaluation_id": parent_evaluation.evaluation_id,
                "train_after_evaluation_id": child_evaluation.evaluation_id,
                "development_aggregate": development_evaluation.aggregate_score if development_evaluation else None,
            },
        )
        obligation_id = sha256_digest(
            canonical_json({"iteration": iteration, "candidate_id": child.candidate_id, "kind": "reflect"})
        )
        self.store.append(
            "DeferredWorkScheduled",
            operation_id(self.store.run_id, "iteration", iteration, "deferred-reflect"),
            {
                "obligation_id": obligation_id,
                "owning_iteration": iteration,
                "candidate_id": child.candidate_id,
                "parent_candidate_id": selected_parent.candidate_id,
                "working_parent_candidate_id": (repair_transaction["working_parent_candidate_id"]
                                                if repair_transaction else parent.candidate_id),
                "selection_parent_ids": list(selection_plan.parents),
                "component_sources": dict(selection_plan.selections),
                "selection_rationale": selection_plan.rationale,
                "session_kind": "reflect",
                "train_case_ids": list(case_ids),
                "train_before_aggregate": parent_evaluation.aggregate_score,
                "train_after_aggregate": child_evaluation.aggregate_score,
                "train_before_case_scores": _case_aggregate_scores(parent_evaluation),
                "train_after_case_scores": _case_aggregate_scores(child_evaluation),
                "accepted_by_minibatch_gate": minibatch_verdict.accepted,
                **({
                    "accepted_by_development_gate": verdict.accepted,
                    "incumbent_candidate_id": final_event.payload["incumbent_candidate_id"],
                    "incumbent_development_aggregate": verdict.before_score,
                }
                   if self.policies.require_development_improvement else {}),
                "parent_development_aggregate": self._latest_development_aggregate(selected_parent.candidate_id),
                "candidate_development_aggregate": (
                    development_evaluation.aggregate_score if development_evaluation else None
                ),
                "changed_components": list(child.change.changed_units) if child.change is not None else [],
                "updates": (dict(_optional_session_mapping(diagnosis, "updates")) if diagnosis else {}),
                "diagnosis": (_optional_session_string(diagnosis, "diagnosis") if diagnosis else "Adopted an eligible existing parent"),
                "patch_phase": patch_phase,
                "acceptance_reason": verdict.reason,
            },
        )
        self._complete_iteration(
            iteration=iteration,
            resulting_candidate=child if verdict.accepted else selected_parent,
            evaluated_candidates=(parent, child),
            accepted=verdict.accepted,
            outcome="accepted" if verdict.accepted else "declined",
        )

    def _reject_mutation(
        self,
        *,
        candidate_operation: str,
        iteration: int,
        parent_ids: tuple[str, ...],
        case_ids: tuple[str, ...],
        diagnosis_operation: str,
        reason: str,
    ) -> None:
        self.store.append(
            "MutationRejected",
            candidate_operation,
            {
                "iteration": iteration,
                "parent_ids": list(parent_ids),
                "batch_case_ids": list(case_ids),
                "diagnosis_operation_id": diagnosis_operation,
                "verification_failure": reason,
            },
        )

    def _complete_rejected_iteration(
        self,
        *,
        iteration: int,
        resulting_parent: Candidate,
        working_parent: Candidate,
        case_ids: tuple[str, ...],
        reason: str,
    ) -> None:
        self._complete_iteration(
            iteration=iteration,
            resulting_candidate=resulting_parent,
            evaluated_candidates=(working_parent,),
            accepted=False,
            outcome="mutation_rejected",
            details={
                "batch_case_ids": list(case_ids),
                "verification_failure": reason,
            },
        )

    def _complete_iteration(
        self,
        *,
        iteration: int,
        resulting_candidate: Candidate,
        evaluated_candidates: Sequence[Candidate],
        accepted: bool,
        outcome: str,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        evaluated_candidate_ids = [candidate.candidate_id for candidate in evaluated_candidates]
        if not evaluated_candidate_ids or len(set(evaluated_candidate_ids)) != len(evaluated_candidate_ids):
            raise ValueError("Iteration completion requires unique evaluated candidate IDs")
        state = self._state()
        if self.policies.require_development_improvement or self.policies.history_only_acceptance:
            resulting_candidate = state.candidates[state.current_accepted_candidate_id]
        if resulting_candidate.candidate_id not in state.accepted_candidate_ids:
            raise ValueError("Iteration resulting candidate must be present in accepted state")
        unknown = sorted(set(evaluated_candidate_ids) - state.candidates.keys())
        if unknown:
            raise ValueError(f"Iteration evaluated candidates are unknown: {unknown}")
        if accepted != (outcome == "accepted"):
            raise ValueError("Only an accepted iteration may use the accepted outcome")
        if accepted and resulting_candidate.candidate_id != evaluated_candidate_ids[-1]:
            raise ValueError("An accepted iteration must carry forward its final evaluated candidate")
        extra = dict(details or {})
        reserved = {
            "schema_version",
            "iteration",
            "resulting_candidate_id",
            "evaluated_candidate_ids",
            "accepted",
            "outcome",
            "wall_seconds",
            "parent_selection_outcome",
        }
        conflicts = sorted(reserved & extra.keys())
        if conflicts:
            raise ValueError(f"Iteration completion details override reserved fields: {conflicts}")
        if self.policies.require_development_improvement or self.policies.history_only_acceptance:
            checkout = getattr(self.scenario.harness_space, "checkout", None)
            if callable(checkout):
                checkout(resulting_candidate.candidate_id)
        self.store.append(
            "IterationCompleted",
            operation_id(self.store.run_id, "iteration", iteration),
            {
                "schema_version": ITERATION_COMPLETION_SCHEMA_VERSION,
                "iteration": iteration,
                "resulting_candidate_id": resulting_candidate.candidate_id,
                "evaluated_candidate_ids": evaluated_candidate_ids,
                "accepted": accepted,
                "outcome": outcome,
                "wall_seconds": self._iteration_wall_seconds(iteration),
                **({"parent_selection_outcome": state.parent_selection.classify(
                    iteration, accepted=accepted, outcome=outcome,
                )} if state.parent_selection.active(iteration) else {}),
                **extra,
            },
        )

    async def _drain_deferred(self) -> None:
        for obligation_id, obligation in sorted(self._state().pending_obligations.items()):
            kind = str(obligation.get("session_kind", ""))
            if kind != "reflect":
                raise ValueError(f"Unknown deferred session kind: {kind}")
            candidate_id = str(obligation.get("candidate_id", ""))
            train_case_ids = _string_list(obligation.get("train_case_ids"), "deferred train case IDs")
            spec = self.scenario.prompt_pack.session(
                "reflect",
                {
                    "iteration": cast(int, obligation.get("owning_iteration")),
                    "candidate_ids": [candidate_id],
                    "train_case_ids": list(train_case_ids),
                    "parent_candidate_id": cast(JsonValue, obligation.get("parent_candidate_id")),
                    "working_parent_candidate_id": cast(
                        JsonValue,
                        obligation.get("working_parent_candidate_id"),
                    ),
                    "selection_parent_ids": cast(JsonValue, obligation.get("selection_parent_ids")),
                    "component_sources": cast(JsonValue, obligation.get("component_sources")),
                    "selection_rationale": cast(JsonValue, obligation.get("selection_rationale")),
                    "train_before_aggregate": cast(JsonValue, obligation.get("train_before_aggregate")),
                    "train_after_aggregate": cast(JsonValue, obligation.get("train_after_aggregate")),
                    "train_before_case_scores": cast(
                        JsonValue,
                        obligation.get("train_before_case_scores"),
                    ),
                    "train_after_case_scores": cast(
                        JsonValue,
                        obligation.get("train_after_case_scores"),
                    ),
                    "accepted_by_minibatch_gate": cast(
                        JsonValue,
                        obligation.get("accepted_by_minibatch_gate"),
                    ),
                    **({
                        "accepted_by_development_gate": obligation.get("accepted_by_development_gate"),
                        "incumbent_candidate_id": obligation.get("incumbent_candidate_id"),
                        "incumbent_development_aggregate": obligation.get("incumbent_development_aggregate"),
                    } if self.policies.require_development_improvement else {}),
                    "parent_development_aggregate": cast(
                        JsonValue,
                        obligation.get("parent_development_aggregate"),
                    ),
                    "candidate_development_aggregate": cast(
                        JsonValue,
                        obligation.get("candidate_development_aggregate"),
                    ),
                    "changed_components": cast(JsonValue, obligation.get("changed_components")),
                    "updates": cast(JsonValue, obligation.get("updates")),
                    "diagnosis": cast(JsonValue, obligation.get("diagnosis")),
                    "acceptance_reason": cast(JsonValue, obligation.get("acceptance_reason")),
                },
            )
            try:
                result = await self._ensure_session(
                    logical_operation_id=operation_id(self.store.run_id, "deferred", obligation_id, "reflect"),
                    spec=spec,
                    source_workspace=None,
                    result_validator=lambda value: _reflection_failure_reason(value, train_case_ids),
                    metrics_context={
                        "stage": "proposal.reflection",
                        "iteration": cast(int, obligation.get("owning_iteration")),
                        "candidate_id": candidate_id,
                    },
                )
            except SessionRetriesExhausted as error:
                self.store.append(
                    "DeferredWorkAbandoned",
                    operation_id(self.store.run_id, "deferred", obligation_id, "abandon"),
                    {
                        "obligation_id": obligation_id,
                        "candidate_id": candidate_id,
                        "reason": str(error),
                    },
                )
                continue
            lessons = _session_list(result, "lessons")
            _validate_lesson_case_ids(lessons, train_case_ids)
            self.store.append(
                "ExtensionStateChanged",
                operation_id(self.store.run_id, "deferred", obligation_id, "lessons"),
                {
                    "namespace": "autosaddler.lessons",
                    "schema_version": "autosaddler-lessons/v1",
                    "candidate_id": candidate_id,
                    "owning_iteration": cast(int, obligation.get("owning_iteration")),
                    "lessons": lessons,
                },
            )
            self.store.append(
                "DeferredWorkCompleted",
                operation_id(self.store.run_id, "deferred", obligation_id, "complete"),
                {"obligation_id": obligation_id, "candidate_id": candidate_id},
            )

    async def _ensure_session(
        self,
        *,
        logical_operation_id: str,
        spec: SessionSpec,
        source_workspace: Path | None,
        metrics_context: Mapping[str, JsonValue] | None = None,
        mutation_session: MutationSession | None = None,
        result_validator: Callable[[SessionResult], str | None] | None = None,
    ) -> SessionResult:
        failed_events = [
            event
            for event in self.store.events_of_type("SessionFailed")
            if event.payload.get("logical_operation_id") == logical_operation_id
            and isinstance(event.payload.get("result"), Mapping)
        ]
        for failed in failed_events:
            self._ensure_session_budget(failed.operation_id, session_result_from(failed.payload["result"]))

        completed_failure: str | None = None
        completed_events = [
            event
            for event in self.store.events_of_type("SessionCompleted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        ]
        for completed in reversed(completed_events):
            result = session_result_from(completed.payload.get("result"))
            completed_failure = _session_failure_reason(result, spec)
            if completed_failure is None and result_validator is not None:
                completed_failure = result_validator(result)
            if completed_failure is not None:
                continue
            self._ensure_session_budget(logical_operation_id, result)
            return result

        starts = [
            event
            for event in self.store.events_of_type("SessionStarted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        ]
        for started in starts:
            if (
                self.store.find("SessionCompleted", started.operation_id) is None
                and self.store.find("SessionFailed", started.operation_id) is None
            ):
                session_id = str(started.payload.get("session_id") or "")
                result_path = self.store.run_dir / "sessions" / session_id.removeprefix("sha256:") / "result.json"
                if result_path.is_file():
                    result = session_result_from(
                        self.store.read_json(result_path.relative_to(self.store.run_dir).as_posix())
                    )
                    result_ref = self.store.write_json(
                        result_path.relative_to(self.store.run_dir).as_posix(),
                        record(result),
                        kind="session-result",
                    )
                    observed_usage_events = [
                        event
                        for event in self.store.events_of_type("ModelUsageObserved")
                        if event.payload.get("attempt_operation_id") == started.operation_id
                    ]
                    observed_usage_sequences = {event.payload.get("usage_sequence") for event in observed_usage_events}
                    recovered_sink: EventModelUsageSink | None = None
                    if len(observed_usage_sequences) < len(result.usage):
                        original_invocation_id = started.payload.get("run_invocation_id")
                        if not isinstance(original_invocation_id, str) and observed_usage_events:
                            original_invocation_id = observed_usage_events[0].payload.get("run_invocation_id")
                        if not isinstance(original_invocation_id, str):
                            original_invocation_id = self.run_invocation_id
                        recovered_sink = EventModelUsageSink(
                            store=self.store,
                            attempt_operation_id=started.operation_id,
                            context={
                                "run_invocation_id": original_invocation_id,
                                "logical_operation_id": logical_operation_id,
                                "session_id": session_id,
                                "session_kind": spec.kind,
                                "provider": type(self.provider).__name__,
                                "attempt": started.payload.get("attempt"),
                                **{
                                    key: value
                                    for key, value in started.payload.items()
                                    if key in {"stage", "iteration", "candidate_id"}
                                },
                            },
                        )
                        for sequence, usage in enumerate(result.usage):
                            if sequence not in observed_usage_sequences:
                                recovered_sink.observe_at(sequence, usage)
                    if recovered_sink is not None and recovered_sink.write_errors:
                        self._record_observability_degradation(
                            attempt_operation=started.operation_id,
                            stage=started.payload.get("stage", "unknown"),
                            errors=recovered_sink.write_errors,
                        )
                    recovery_error = _session_failure_reason(result, spec)
                    if recovery_error is None and result_validator is not None:
                        recovery_error = result_validator(result)
                    terminal_payload: dict[str, JsonValue] = {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "result": record(result),
                        "result_artifact": record(result_ref),
                        "wall_seconds": 0.0,
                        "recovered_from_result_artifact": True,
                    }
                    if recovery_error is None:
                        request_artifact = started.payload.get("request")
                        if not isinstance(request_artifact, Mapping):
                            raise TypeError("Session request artifact must be an object")
                        request_value = self.store.read_json(str(request_artifact.get("uri", "")))
                        if not isinstance(request_value, Mapping):
                            raise TypeError("Session request must be an object")
                        mutation_delta = self._capture_mutation_delta(
                            mutation_session,
                            self.store.run_dir / str(request_value.get("workspace", "")),
                            started.operation_id,
                        )
                        recovery_error = _workspace_delta_failure_reason(result, mutation_delta)
                    if recovery_error is None:
                        if mutation_delta is not None:
                            terminal_payload["workspace_delta"] = record(mutation_delta)
                        self.store.append("SessionCompleted", started.operation_id, terminal_payload)
                        self._ensure_session_budget(logical_operation_id, result)
                        return result
                    self._ensure_session_budget(started.operation_id, result)
                    self.store.append(
                        "SessionFailed",
                        started.operation_id,
                        {
                            **terminal_payload,
                            "status": result.status,
                            "error": recovery_error,
                            "usage_incomplete": False,
                        },
                    )
                    continue
                self.store.append(
                    "SessionFailed",
                    started.operation_id,
                    {
                        "logical_operation_id": logical_operation_id,
                        "session_id": started.payload.get("session_id"),
                        "status": "interrupted",
                        "error": "Session start had no terminal event during replay",
                        "wall_seconds": 0.0,
                        "usage_incomplete": True,
                    },
                )

        attempt = len(starts) + 1
        invocation_attempts = sum(
            1 for started in starts if started.payload.get("run_invocation_id") == self.run_invocation_id
        )
        remaining_attempts = max(0, self.session_retries + 1 - invocation_attempts)
        max_attempts = len(starts) + remaining_attempts
        last_error = completed_failure or "session retry budget exhausted"
        while attempt <= max_attempts:
            session_id = sha256_digest(canonical_json({"operation_id": logical_operation_id, "attempt": attempt}))
            attempt_workspace = self.store.run_dir / "workspaces" / ".attempts" / session_id.removeprefix("sha256:")
            _prepare_session_attempt_workspace(source_workspace, attempt_workspace)
            attempt_operation = f"{logical_operation_id}:attempt:{attempt}"
            usage_context: dict[str, JsonValue] = {
                "run_invocation_id": self.run_invocation_id,
                "logical_operation_id": logical_operation_id,
                "session_id": session_id,
                "session_kind": spec.kind,
                "provider": type(self.provider).__name__,
                "attempt": attempt,
                **dict(metrics_context or {}),
            }
            usage_sink = EventModelUsageSink(
                store=self.store,
                attempt_operation_id=attempt_operation,
                context=usage_context,
            )
            request = SessionRequest(
                session_id=session_id,
                operation_id=attempt_operation,
                spec=spec,
                workspace=attempt_workspace,
                timeout_seconds=self._session_timeout(spec.kind),
                usage_observer=usage_sink.observe,
                trace_dir=(self.store.run_dir / "sessions" / session_id.removeprefix("sha256:")),
            )
            request_ref = self.store.write_json(
                f"sessions/{session_id.removeprefix('sha256:')}/request.json",
                {
                    "session_id": session_id,
                    "operation_id": request.operation_id,
                    "spec": record(spec),
                    "workspace": _relative_workspace(self.store.run_dir, attempt_workspace),
                    "timeout_seconds": request.timeout_seconds,
                },
                kind="session-request",
            )
            self.store.append(
                "SessionStarted",
                attempt_operation,
                {
                    "logical_operation_id": logical_operation_id,
                    "session_id": session_id,
                    "attempt": attempt,
                    "request": record(request_ref),
                    "run_invocation_id": self.run_invocation_id,
                    **dict(metrics_context or {}),
                },
            )
            attempt_started = time.monotonic()
            try:
                result = await self.provider.run(request)
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
                if not any(
                    event.payload.get("attempt_operation_id") == attempt_operation
                    for event in self.store.events_of_type("ModelUsageObserved")
                ):
                    usage_sink.observe(
                        Usage(
                            status="failed",
                            error_type=type(error).__name__,
                            usage_incomplete=True,
                        )
                    )
                self.store.append(
                    "SessionFailed",
                    attempt_operation,
                    {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "status": "failed",
                        "error": last_error,
                        "wall_seconds": time.monotonic() - attempt_started,
                        "usage_incomplete": True,
                        **dict(metrics_context or {}),
                    },
                )
                if isinstance(error, FatalSessionError):
                    raise
            else:
                result_ref = self.store.write_json(
                    f"sessions/{session_id.removeprefix('sha256:')}/result.json",
                    record(result),
                    kind="session-result",
                )
                last_error = _session_failure_reason(result, spec)
                if last_error is None and result_validator is not None:
                    last_error = result_validator(result)
                observed_usage_sequences = {
                    event.payload.get("usage_sequence")
                    for event in self.store.events_of_type("ModelUsageObserved")
                    if event.payload.get("attempt_operation_id") == attempt_operation
                }
                for sequence, usage in enumerate(result.usage):
                    if sequence not in observed_usage_sequences:
                        usage_sink.observe_at(sequence, usage)
                if last_error is not None and not result.usage and not observed_usage_sequences:
                    usage_sink.observe(
                        Usage(
                            status=result.status if result.status != "completed" else "failed",
                            error_type="SessionResultError",
                            usage_incomplete=True,
                        )
                    )
                if usage_sink.write_errors:
                    self._record_observability_degradation(
                        attempt_operation=attempt_operation,
                        stage=(metrics_context or {}).get("stage", "unknown"),
                        errors=usage_sink.write_errors,
                    )
                if last_error is None:
                    mutation_delta = self._capture_mutation_delta(
                        mutation_session,
                        attempt_workspace,
                        attempt_operation,
                    )
                    last_error = _workspace_delta_failure_reason(result, mutation_delta)
                if last_error is None:
                    terminal_payload: dict[str, JsonValue] = {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "result": record(result),
                        "result_artifact": record(result_ref),
                        "wall_seconds": time.monotonic() - attempt_started,
                        **dict(metrics_context or {}),
                    }
                    if mutation_delta is not None:
                        terminal_payload["workspace_delta"] = record(mutation_delta)
                    self.store.append(
                        "SessionCompleted",
                        attempt_operation,
                        terminal_payload,
                    )
                    self._ensure_session_budget(logical_operation_id, result)
                    return result
                self._ensure_session_budget(attempt_operation, result)
                self.store.append(
                    "SessionFailed",
                    attempt_operation,
                    {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "status": result.status,
                        "error": last_error,
                        "result": record(result),
                        "result_artifact": record(result_ref),
                        "wall_seconds": time.monotonic() - attempt_started,
                        "usage_incomplete": usage_sink.observed_count > 0,
                        **dict(metrics_context or {}),
                    },
                )
            if usage_sink.write_errors:
                self._record_observability_degradation(
                    attempt_operation=attempt_operation,
                    stage=(metrics_context or {}).get("stage", "unknown"),
                    errors=usage_sink.write_errors,
                )
            if attempt < max_attempts and self.session_retry_backoff_seconds:
                await asyncio.sleep(self.session_retry_backoff_seconds * (2 ** (attempt - 1)))
            attempt += 1
        raise SessionRetriesExhausted(f"Provider session failed after {max_attempts} attempts: {last_error}")

    def _capture_mutation_delta(
        self,
        session: MutationSession | None,
        attempt_workspace: Path,
        attempt_operation_id: str,
    ) -> WorkspaceDelta | None:
        if session is None:
            return None
        return self.scenario.harness_space.capture_attempt_delta(
            session,
            attempt_workspace,
            attempt_operation_id=attempt_operation_id,
        )

    def _mutation_outcome(
        self,
        *,
        logical_operation_id: str,
        result: SessionResult,
    ) -> MutationOutcome:
        completed = next(
            event
            for event in self.store.events_of_type("SessionCompleted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        )
        raw_delta = completed.payload.get("workspace_delta")
        delta = None
        if isinstance(raw_delta, Mapping):
            raw_artifact = raw_delta.get("artifact")
            if not isinstance(raw_artifact, Mapping):
                raise TypeError("Workspace delta artifact must be an object")
            raw_paths = raw_delta.get("changed_paths")
            if not isinstance(raw_paths, list) or not all(isinstance(path, str) for path in raw_paths):
                raise TypeError("Workspace delta changed paths must be strings")
            delta = WorkspaceDelta(
                attempt_operation_id=str(raw_delta.get("attempt_operation_id", "")),
                changed_paths=tuple(raw_paths),
                artifact=ArtifactRef(
                    uri=str(raw_artifact.get("uri", "")),
                    kind=str(raw_artifact.get("kind", "")),
                    sha256=str(raw_artifact["sha256"]) if raw_artifact.get("sha256") is not None else None,
                    bytes=int(raw_artifact["bytes"]) if raw_artifact.get("bytes") is not None else None,
                ),
            )
        outcome = MutationOutcome(
            result=result,
            workspace_delta=delta,
        )
        delta_error = _workspace_delta_failure_reason(result, delta)
        if delta_error is not None:
            raise ValueError(delta_error)
        return outcome

    async def _ensure_evaluation(
        self,
        *,
        logical_operation_id: str,
        candidate: Candidate,
        cases: Sequence[Case],
        purpose: str,
        iteration: int,
    ) -> Evaluation:
        completed = self.store.find("EvaluationCompleted", logical_operation_id)
        if completed is not None:
            evaluation = evaluation_from(completed.payload.get("evaluation"))
            self._ensure_evaluation_budget(logical_operation_id, evaluation)
            return evaluation
        split = cases[0].split if cases else None
        if split is None or any(case.split != split for case in cases):
            raise ValueError("Evaluation cases must be a non-empty single split")
        self.store.append(
            "EvaluationStarted",
            logical_operation_id,
            {
                "candidate_id": candidate.candidate_id,
                "case_ids": [case.case_id for case in cases],
                "split": split,
                "purpose": purpose,
                "iteration": iteration,
            },
        )
        evaluation_id = sha256_digest(logical_operation_id)
        artifact_prefix = {
            "train": "evaluations",
            "development": "quarantine/dev",
            "test": "post_optimization/test",
        }[split]
        context = EvaluationContext(
            run_id=self.store.run_id,
            operation_id=logical_operation_id,
            iteration=iteration,
            purpose=cast(Any, purpose),
            split=split,
            repetitions=self.scenario.evaluation_repetitions,
            capture_traces=split == "train",
            artifact_dir=self.store.run_dir / artifact_prefix / evaluation_id.removeprefix("sha256:"),
            attempt_sink=EventEvaluationAttemptSink(
                store=self.store,
                evaluation_operation_id=logical_operation_id,
                metrics_context={
                    "run_invocation_id": self.run_invocation_id,
                    "candidate_id": candidate.candidate_id,
                    "iteration": iteration,
                    "split": split,
                    "evaluation_purpose": purpose,
                },
            ),
        )
        evaluation = await self.scenario.evaluator.evaluate(candidate, cases, context)
        if self.policies.require_training_protection:
            fingerprint = evaluation_evaluator_fingerprint(evaluation)
            expected_fingerprint = self._state().training_evaluator_fingerprint
            if expected_fingerprint is not None and fingerprint != expected_fingerprint:
                raise ValueError("Training protection evaluator fingerprint changed across evaluations")
        evaluation_ref = self.store.write_json(
            f"{artifact_prefix}/{evaluation.evaluation_id.removeprefix('sha256:')}/evaluation.json",
            record(evaluation),
            kind="evaluation",
        )
        self.store.append(
            "EvaluationCompleted",
            logical_operation_id,
            {"evaluation": record(evaluation), "artifact": record(evaluation_ref)},
        )
        self._ensure_evaluation_budget(logical_operation_id, evaluation)
        return evaluation

    async def _ensure_test_evaluation(self, *, candidate: Candidate) -> Evaluation:
        logical_operation_id = operation_id(self.store.run_id, "test")
        completed = self.store.find("TestEvaluationCompleted", logical_operation_id)
        if completed is not None:
            evaluation = evaluation_from(completed.payload.get("evaluation"))
            self._ensure_evaluation_budget(logical_operation_id, evaluation)
            return evaluation
        cases = self.scenario.test_cases
        if not cases or any(case.split != "test" for case in cases):
            raise ValueError("Post-optimization test cases must be a non-empty test split")
        self.store.append(
            "TestEvaluationStarted",
            logical_operation_id,
            {
                "candidate_id": candidate.candidate_id,
                "case_ids": [case.case_id for case in cases],
                "split": "test",
                "purpose": "test",
                "iteration": None,
            },
        )
        evaluation_id = sha256_digest(logical_operation_id)
        artifact_prefix = "post_optimization/test"
        context = EvaluationContext(
            run_id=self.store.run_id,
            operation_id=logical_operation_id,
            iteration=None,
            purpose="test",
            split="test",
            repetitions=self.scenario.evaluation_repetitions,
            capture_traces=False,
            artifact_dir=self.store.run_dir / artifact_prefix / evaluation_id.removeprefix("sha256:"),
            attempt_sink=EventEvaluationAttemptSink(
                store=self.store,
                evaluation_operation_id=logical_operation_id,
                metrics_context={
                    "run_invocation_id": self.run_invocation_id,
                    "candidate_id": candidate.candidate_id,
                    "iteration": None,
                    "split": "test",
                    "evaluation_purpose": "test",
                },
            ),
        )
        evaluation = await self.scenario.evaluator.evaluate(candidate, cases, context)
        evaluation_ref = self.store.write_json(
            f"{artifact_prefix}/{evaluation.evaluation_id.removeprefix('sha256:')}/evaluation.json",
            record(evaluation),
            kind="evaluation",
        )
        self.store.append(
            "TestEvaluationCompleted",
            logical_operation_id,
            {"evaluation": record(evaluation), "artifact": record(evaluation_ref)},
        )
        self._ensure_evaluation_budget(logical_operation_id, evaluation)
        return evaluation

    def _ensure_session_budget(self, logical_operation_id: str, result: SessionResult) -> None:
        self.store.append(
            "BudgetUpdated",
            f"{logical_operation_id}:budget",
            {"source": "session", "logical_operation_id": logical_operation_id, "delta": record(result.cost)},
        )

    def _session_timeout(self, kind: str) -> float:
        if kind == "evolve":
            return self.selection_timeout_seconds
        if kind == "diagnose_patch":
            return self.diagnosis_patch_timeout_seconds
        if kind == "reflect":
            return self.reflection_timeout_seconds
        raise ValueError(f"Unknown session kind: {kind}")

    def _iteration_wall_seconds(self, iteration: int) -> float:
        started = self._iteration_started_at.get(iteration)
        if started is None:
            raise RuntimeError(f"Iteration {iteration} has no monotonic start time")
        return time.monotonic() - started

    def _run_wall_seconds(self) -> float:
        started = getattr(self, "_run_invocation_started_at", None)
        if not isinstance(started, float):
            raise RuntimeError("Run invocation has no monotonic start time")
        return time.monotonic() - started

    def _record_observability_degradation(
        self,
        *,
        attempt_operation: str,
        stage: JsonValue,
        errors: Sequence[str],
    ) -> None:
        self.store.append(
            "ObservabilityDegraded",
            f"{attempt_operation}:observability-degraded",
            {
                "run_invocation_id": self.run_invocation_id,
                "attempt_operation_id": attempt_operation,
                "stage": stage,
                "errors": list(errors),
            },
        )

    def _ensure_evaluation_budget(self, logical_operation_id: str, evaluation: Evaluation) -> None:
        self.store.append(
            "BudgetUpdated",
            f"{logical_operation_id}:budget",
            {
                "source": "evaluation",
                "logical_operation_id": logical_operation_id,
                "attempted_rollouts": evaluation.attempted_rollouts,
                "valid_rollouts": evaluation.valid_rollouts,
            },
        )

    def _select_best(self) -> tuple[Candidate, Evaluation | None]:
        state = self._state()
        if self.policies.history_only_acceptance:
            return state.candidates[state.current_accepted_candidate_id], None
        if self.policies.development_max_prompt_regression is not None:
            current = state.current_accepted_candidate_id
            if current is None:
                raise ValueError("Development acceptance requires a current accepted incumbent")
            return state.candidates[current], state.accepted_development_evaluations[current]
        candidates = []
        for candidate_id in state.accepted_candidate_ids:
            if self.policies.require_development_improvement:
                evaluation = state.accepted_development_evaluations[candidate_id]
                candidates.append((state.candidates[candidate_id], evaluation))
                continue
            evaluations = [
                evaluation
                for evaluation in state.evaluations.values()
                if evaluation.candidate_id == candidate_id and evaluation.split == "development"
            ]
            if evaluations:
                candidates.append((state.candidates[candidate_id], evaluations[-1]))
        return self.policies.ranking.select(candidates)

    def _latest_development_aggregate(self, candidate_id: str) -> float | None:
        if self.policies.require_development_improvement:
            evaluation = self._state().accepted_development_evaluations.get(candidate_id)
            return evaluation.aggregate_score if evaluation is not None else None
        evaluations = [
            evaluation
            for evaluation in self._state().evaluations.values()
            if evaluation.candidate_id == candidate_id and evaluation.split == "development"
        ]
        return evaluations[-1].aggregate_score if evaluations else None

    def _state(self) -> RunState:
        events = self.store.events()
        started = next((event for event in events if event.event_type == "RunStarted"), None)
        if started is not None:
            for key, value in (("history_only_acceptance", self.policies.history_only_acceptance),
                    ("training_protection_max_failures", self.policies.training_protection_max_failures),
                    ("protect_skipped_cases", self.policies.protect_skipped_cases)):
                if started.payload.get(key, False if type(value) is bool else 0) != value:
                    raise ValueError("Cannot change history acceptance policy when resuming a run")
            if (started.payload.get("training_protection_window_size") != self.policies.training_protection_window_size
                    or started.payload.get("initial_protected_case_order", []) != list(self.initial_protected_case_order)):
                raise ValueError("Protection window or initial order changed across resume")
            if self.policies.history_only_acceptance and started.payload.get("evaluation_repetitions") != self.scenario.evaluation_repetitions:
                raise ValueError("Cannot change history evaluation repetitions when resuming")
            if started.payload.get("development_max_prompt_regression") != self.policies.development_max_prompt_regression:
                raise ValueError("Cannot change development acceptance policy when resuming a run")
            if (started.payload.get("initial_protected_case_ids", []) != list(self.initial_protected_case_ids)
                    or started.payload.get("initial_protection_evaluation_id") != self.initial_protection_evaluation_id):
                raise ValueError("Cannot change initial protection declaration when resuming a run")
            if self.initial_protected_case_ids and (candidate_from(started.payload.get("seed_candidate")).candidate_id
                    != self.scenario.harness_space.seed().candidate_id):
                raise ValueError("Cannot change initial protection seed when resuming a run")
            protection_mode = started.payload.get("require_training_protection") is True
            if protection_mode != self.policies.require_training_protection:
                raise ValueError("Cannot change training protection mode when resuming a run")
            if protection_mode and (
                started.payload.get("training_protection_schema_version") != TRAINING_PROTECTION_SCHEMA_VERSION
                or started.payload.get("training_case_ids") != [case.case_id for case in self.scenario.train_cases]
            ):
                raise ValueError("Cannot change training protection protocol or cases when resuming a run")
            recorded_mode = started.payload.get("require_development_improvement") is True
            if recorded_mode != self.policies.require_development_improvement:
                raise ValueError("Cannot change development acceptance mode when resuming a run")
            if recorded_mode and (
                started.payload.get("development_case_ids") != [case.case_id for case in self.scenario.development_cases]
                or started.payload.get("evaluation_repetitions") != self.scenario.evaluation_repetitions
            ):
                raise ValueError("Cannot change development acceptance cases or repetitions when resuming a run")
        state = RunState.replay(events)
        selection = state.parent_selection
        if selection.mode is not None and (
                selection.mode != self.policies.parent_selection_mode
                or selection.failure_threshold != self.policies.parent_selection_failure_threshold):
            raise ValueError("Cannot change parent selection protocol when resuming a run")
        return state

    def _load_result(self) -> OptimizationResult:
        value = self.store.read_json("result.json")
        if not isinstance(value, Mapping):
            raise TypeError("Optimization result must be an object")
        return OptimizationResult(
            run_id=str(value.get("run_id", "")),
            selected_candidate_id=str(value.get("selected_candidate_id", "")),
            development_score=float(value["development_score"]) if value.get("development_score") is not None else None,
            iterations=int(value.get("iterations")),
            test_score=float(value["test_score"]) if value.get("test_score") is not None else None,
        )


def _required_score(evaluation: Evaluation) -> float:
    if evaluation.aggregate_score is None:
        raise ValueError("Selected development evaluation has no valid aggregate")
    return evaluation.aggregate_score


def _prepare_session_attempt_workspace(source: Path | None, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source is None:
        destination.mkdir()
        return

    if not source.is_dir():
        raise FileNotFoundError(f"Session source workspace does not exist: {source}")

    source_root = source.resolve()

    def ignore(path: str, names: list[str]) -> set[str]:
        current = Path(path).resolve()
        ignored: set[str] = set()
        if current == source_root:
            ignored.update({".git", ".github", ".claude", ".copilot", "AGENTS.md", "CLAUDE.md"})
        if current.name == ".autosaddler":
            ignored.update({"session_output.json", "session_output_schema.json"})
        return ignored.intersection(names)

    shutil.copytree(source, destination, symlinks=True, ignore=ignore)


def _case_aggregate_scores(evaluation: Evaluation) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for case_id in evaluation.requested_case_ids:
        scores = [
            observation.score
            for observation in evaluation.observations
            if observation.case_id == case_id and observation.is_valid and observation.score is not None
        ]
        result[case_id] = sum(scores) / len(scores) if scores else None
    return result


def _session_failure_reason(result: SessionResult, spec: SessionSpec) -> str | None:
    if result.status != "completed":
        return result.error or f"session ended with status {result.status}"
    if not result.raw_response.strip():
        return "session returned an empty final response"
    if result.structured_output is None:
        return "session completed without structured output"
    return session_output_validation_error(spec.output_schema, result.structured_output)


def _selection_plan(result: SessionResult, allowed: tuple[str, ...]) -> CompositionPlan:
    output = result.structured_output
    if output is None:
        raise ValueError("Evolution session produced no structured output")
    parent_ids = _string_list(output.get("parent_ids"), "evolution parent_ids")
    if len(set(parent_ids)) != len(parent_ids) or any(parent_id not in allowed for parent_id in parent_ids):
        raise ValueError("Evolution session must select unique accepted parents")
    sources_value = output.get("component_sources", {})
    if not isinstance(sources_value, Mapping) or any(
        not isinstance(component, str) or not isinstance(source_id, str)
        for component, source_id in sources_value.items()
    ):
        raise TypeError("Evolution component_sources must map component IDs to candidate IDs")
    raw_selections = cast(Mapping[str, str], sources_value)
    selections = {component: source_id for component, source_id in raw_selections.items() if source_id != parent_ids[0]}
    source_ids = set(selections.values())
    if any(source_id not in parent_ids for source_id in source_ids):
        raise ValueError("Every composition source must be declared in parent_ids")
    if set(parent_ids[1:]) != source_ids - {parent_ids[0]}:
        raise ValueError("Every additional composition parent must supply a component")
    rationale_value = output.get("rationale", "Selected an accepted parent without composition.")
    if not isinstance(rationale_value, str) or not rationale_value:
        raise TypeError("Evolution rationale must be a non-empty string")
    return CompositionPlan(
        parents=parent_ids,
        selections=dict(selections),
        overrides={},
        rationale=rationale_value,
    )


def _selection_failure_reason(result: SessionResult, allowed: tuple[str, ...]) -> str | None:
    try:
        _selection_plan(result, allowed)
    except (TypeError, ValueError) as error:
        return str(error)
    return None


def _workspace_delta_failure_reason(result: SessionResult, delta: WorkspaceDelta | None) -> str | None:
    output = result.structured_output
    if not isinstance(output, Mapping) or "changed_paths" not in output:
        return None
    declared = output.get("changed_paths")
    if not isinstance(declared, list) or any(not isinstance(path, str) for path in declared):
        return "Session output changed_paths must be a list of strings"
    observed = set(delta.changed_paths) if delta is not None else set()
    if set(declared) != observed:
        return f"Session output changed_paths do not match workspace delta: declared={sorted(declared)!r}, observed={sorted(observed)!r}"
    return None


def _optional_session_mapping(result: SessionResult, key: str) -> Mapping[str, JsonValue]:
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Session output must be an object")
    value = output.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Session output {key!r} must be an object")
    return cast(Mapping[str, JsonValue], value)


def _optional_session_string(result: SessionResult, *keys: str) -> str:
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Session output must be an object")
    for key in keys:
        value = output.get(key)
        if isinstance(value, str):
            return value
    return ""


def _session_list(result: SessionResult, key: str) -> list[JsonValue]:
    output = result.structured_output
    if output is None or not isinstance(output.get(key), list):
        raise TypeError(f"Session output {key!r} must be a list")
    return cast(list[JsonValue], output[key])


def _string_list(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{label} must be a non-empty list of strings")
    return tuple(value)


def _validate_lesson_case_ids(
    lessons: Sequence[JsonValue],
    train_case_ids: Sequence[str],
) -> None:
    allowed = set(train_case_ids)
    for index, lesson in enumerate(lessons):
        if not isinstance(lesson, Mapping):
            raise TypeError(f"Reflection lesson {index} must be an object")
        evidence_case_ids = lesson.get("evidence_case_ids")
        if not isinstance(evidence_case_ids, list) or any(
            not isinstance(case_id, str) for case_id in evidence_case_ids
        ):
            raise TypeError(f"Reflection lesson {index} evidence_case_ids must be strings")
        unknown = sorted(set(evidence_case_ids) - allowed)
        if unknown:
            raise ValueError(f"Reflection lesson {index} references non-training case IDs: {unknown}")


def _reflection_failure_reason(result: SessionResult, train_case_ids: Sequence[str]) -> str | None:
    try:
        lessons = _session_list(result, "lessons")
        _validate_lesson_case_ids(lessons, train_case_ids)
    except (TypeError, ValueError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def _verdict(value: object) -> PatchVerdict:
    if not isinstance(value, Mapping):
        raise TypeError("Acceptance verdict must be an object")
    compared_value = value.get("compared_case_ids")
    if not isinstance(compared_value, list) or any(not isinstance(item, str) for item in compared_value):
        raise TypeError("compared case IDs must be a list of strings")
    before_score = value.get("before_score")
    after_score = value.get("after_score")
    return PatchVerdict(
        before_score=float(before_score) if before_score is not None else None,
        after_score=float(after_score) if after_score is not None else None,
        compared_case_ids=tuple(compared_value),
        accepted=value.get("accepted") is True,
        reason=str(value.get("reason", "")),
    )


def _relative_workspace(run_dir: Path, workspace: Path) -> str:
    resolved = workspace.resolve()
    if not resolved.is_relative_to(run_dir):
        raise ValueError(f"Session workspace must be inside the run directory: {workspace}")
    return resolved.relative_to(run_dir).as_posix()
