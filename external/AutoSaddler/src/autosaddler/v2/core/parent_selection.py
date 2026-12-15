"""Deterministic, journal-derived scheduling; candidate choice stays with evolve."""
from __future__ import annotations

from dataclasses import dataclass, field

from autosaddler.v2.core.events import RunEvent

PARENT_SELECTION_SCHEMA_VERSION = "autosaddler-parent-selection/v1"
PARENT_SELECTION_MODES = ("every_case", "event_triggered", "incumbent_only")


def validate_parent_selection(mode: str, threshold: int, *, development_gate: bool) -> None:
    if mode not in PARENT_SELECTION_MODES:
        raise ValueError(f"parent_selection_mode must be one of {PARENT_SELECTION_MODES}")
    if type(threshold) is not int or threshold < 1:
        raise ValueError("parent_selection_failure_threshold must be a positive integer")
    if mode != "every_case" and not development_gate:
        raise ValueError("Incumbent parent selection requires full DEV acceptance")


@dataclass
class ParentSelectionState:
    mode: str | None = None
    failure_threshold: int = 5
    effective_iteration: int = 0
    accepted_candidate_ids: list[str] = field(default_factory=list)
    incumbent_candidate_id: str | None = None
    observed_candidate_ids: list[str] = field(default_factory=list)
    failure_count: int = 0
    decisions: dict[int, dict] = field(default_factory=dict)
    requests: dict[int, list[RunEvent]] = field(default_factory=dict)
    outcomes: dict[int, str] = field(default_factory=dict)
    patch_parents: dict[int, str] = field(default_factory=dict)
    completed_patches: set[int] = field(default_factory=set)
    selection_started: set[int] = field(default_factory=set)
    invalid_evaluations: set[int] = field(default_factory=set)
    started_iterations: set[int] = field(default_factory=set)
    frozen_parents: dict[int, tuple[str, str]] = field(default_factory=dict)
    accepted_iterations: set[int] = field(default_factory=set)
    session_contexts: dict[str, dict] = field(default_factory=dict)
    successful_train_before: set[int] = field(default_factory=set)
    evaluation_requests: dict[str, dict] = field(default_factory=dict)
    evaluation_repetitions: int = 1
    development_case_ids: tuple[str, ...] = ()

    def active(self, iteration: int) -> bool:
        return self.mode is not None and iteration >= self.effective_iteration

    def decision(self, iteration: int) -> dict:
        if not self.active(iteration):
            raise ValueError("Parent selection decision precedes the enabled protocol boundary")
        reasons = []
        requests = self.requests.get(iteration, [])
        if self.mode == "incumbent_only":
            reasons.append("incumbent_only")
        else:
            if set(self.accepted_candidate_ids) - set(self.observed_candidate_ids):
                reasons.append("accepted_candidates_added")
            reasons.extend(dict.fromkeys(f"explicit_{event.payload['kind']}_request" for event in requests))
            if self.failure_count >= self.failure_threshold:
                reasons.append("patch_failure_threshold")
        evolve = self.mode == "event_triggered" and bool(reasons)
        return {
            "schema_version": PARENT_SELECTION_SCHEMA_VERSION,
            "iteration": iteration,
            "mode": self.mode,
            "action": "evolve" if evolve else "incumbent",
            "reasons": reasons or ["incumbent_default"],
            "incumbent_candidate_id": self.incumbent_candidate_id,
            "eligible_candidate_ids": list(self.accepted_candidate_ids),
            "failures_since_selection": self.failure_count,
            "failure_threshold": self.failure_threshold,
            "request_operation_ids": [event.operation_id for event in requests],
        }

    def classify(self, iteration: int, *, accepted: bool, outcome: str) -> str:
        if accepted != (iteration in self.accepted_iterations):
            raise ValueError("Iteration acceptance disagrees with formal evolution evidence")
        if accepted:
            return "accepted"
        if outcome == "no_training_failures":
            if (iteration in self.patch_parents or iteration not in self.successful_train_before
                    or iteration in self.invalid_evaluations):
                raise ValueError("Skipped iteration requires successful train-before evidence and no patch entry")
            return "skipped"
        if iteration not in self.patch_parents:
            return "no_patch"
        if iteration not in self.completed_patches or iteration in self.invalid_evaluations:
            return "infrastructure_failure"
        working_parent, incumbent = self.frozen_parents.get(iteration, (
            self.patch_parents[iteration], self.decisions[iteration]["incumbent_candidate_id"],
        ))
        if working_parent != incumbent:
            return "alternate_parent_failure"
        return "incumbent_patch_failure"

    def _evaluation_complete(self, operation_id: str, evaluation: dict) -> bool:
        expected = self.evaluation_requests.get(operation_id)
        if expected is None:
            return False
        cases = tuple(expected.get("case_ids", ()))
        repetitions = self.evaluation_repetitions
        if (not cases or len(set(cases)) != len(cases)
                or type(repetitions) is not int or repetitions < 1
                or any(evaluation.get(key) != expected.get(key)
                       for key in ("candidate_id", "iteration", "split", "purpose"))
                or tuple(evaluation.get("requested_case_ids", ())) != cases):
            return False
        if (expected.get("purpose") == "development" and self.development_case_ids
                and cases != self.development_case_ids):
            return False
        rows = evaluation.get("observations", [])
        expected_keys = {(case_id, repetition) for case_id in cases for repetition in range(repetitions)}
        actual_keys = [(row.get("case_id"), row.get("repetition")) for row in rows]
        return (len(actual_keys) == len(expected_keys) and set(actual_keys) == expected_keys
                and all(row.get("score") is not None
                        and row.get("disposition") in ("success", "task_failure")
                        and row.get("candidate_id") == expected.get("candidate_id")
                        and row.get("split") == expected.get("split") for row in rows))

    @classmethod
    def replay(cls, events: tuple[RunEvent, ...]) -> "ParentSelectionState":
        state = cls()
        seen = {}
        for event in events:
            key = (event.event_type, event.operation_id)
            if key in seen:
                if event.payload != seen[key]:
                    raise ValueError("Conflicting parent selection journal event")
                continue
            seen[key] = event.payload
            state._apply(event)
        return state

    def _apply(self, event: RunEvent) -> None:
        payload = event.payload
        if event.event_type == "SessionStarted":
            self.session_contexts[event.operation_id] = {
                key: payload[key] for key in ("stage", "iteration", "candidate_id") if key in payload
            }
        elif event.event_type in ("SessionCompleted", "SessionFailed"):
            # Artifact-recovery terminals historically omit their metrics context.
            payload = {**self.session_contexts.get(event.operation_id, {}), **payload}
        elif event.event_type == "EvaluationStarted":
            # A legacy seed evaluation can finish after protocol enablement.
            self.evaluation_requests[event.operation_id] = dict(payload)
        iteration = payload.get("iteration")
        if event.event_type == "EvaluationCompleted":
            expected = self.evaluation_requests.get(event.operation_id)
            iteration = (expected if expected is not None else payload["evaluation"]).get("iteration")
        if event.event_type == "RunStarted":
            seed = payload["seed_candidate"]["candidate_id"]
            self.accepted_candidate_ids = [seed]
            self.incumbent_candidate_id = seed
            self.evaluation_repetitions = payload.get("evaluation_repetitions", 1)
            self.development_case_ids = tuple(payload.get("development_case_ids", ()))
        elif event.event_type == "IterationStarted":
            self.started_iterations.add(iteration)
        elif event.event_type == "EvolutionRecorded" and payload.get("accepted") is True:
            candidate = payload["candidate_id"]
            if candidate not in self.accepted_candidate_ids:
                self.accepted_candidate_ids.append(candidate)
            self.incumbent_candidate_id = candidate
            self.failure_count = 0
            self.accepted_iterations.add(iteration)
        elif event.event_type == "ParentSelectionPolicyEnabled":
            mode = payload.get("mode")
            threshold = payload.get("failure_threshold")
            boundary = payload.get("effective_iteration")
            validate_parent_selection(mode, threshold, development_gate=True)
            if (self.mode is not None or mode == "every_case"
                    or payload.get("schema_version") != PARENT_SELECTION_SCHEMA_VERSION
                    or type(boundary) is not int or boundary < 0
                    or boundary != 1 + max(self.started_iterations, default=-1)
                    or payload.get("accepted_candidate_ids") != self.accepted_candidate_ids
                    or payload.get("incumbent_candidate_id") != self.incumbent_candidate_id):
                raise ValueError("Invalid parent selection protocol enablement")
            self.mode, self.failure_threshold, self.effective_iteration = mode, threshold, boundary
            self.observed_candidate_ids = list(self.accepted_candidate_ids)
            self.failure_count = 0
        elif event.event_type == "ParentSelectionRequested":
            if (self.mode != "event_triggered" or type(iteration) is not int or not self.active(iteration)
                    or iteration in self.decisions or iteration in self.outcomes
                    or payload.get("kind") not in ("branch", "composition")
                    or any(not isinstance(payload.get(key), str) or not payload[key].strip()
                           for key in ("rationale", "origin"))):
                raise ValueError("Invalid explicit parent selection request")
            self.requests.setdefault(iteration, []).append(event)
        elif event.event_type == "ParentSelectionDecided":
            if (type(iteration) is not int or iteration in self.decisions
                    or dict(payload) != self.decision(iteration)):
                raise ValueError("Recorded parent selection decision disagrees with journal evidence")
            self.decisions[iteration] = dict(payload)
        elif type(iteration) is int and self.active(iteration):
            if event.event_type == "TrainingProtectionFrozen":
                self.frozen_parents[iteration] = (
                    payload["working_parent_candidate_id"], payload["incumbent_candidate_id"],
                )
            elif event.event_type == "SessionStarted":
                if payload.get("stage") == "proposal.selection":
                    decision = self.decisions.get(iteration)
                    if decision is None or decision["action"] != "evolve":
                        raise ValueError("Selection session requires a persisted evolve decision")
                    if iteration not in self.selection_started:
                        self.failure_count = 0
                        self.observed_candidate_ids = list(decision["eligible_candidate_ids"])
                        self.selection_started.add(iteration)
                elif payload.get("stage") == "proposal.patch":
                    parent = payload.get("candidate_id")
                    if not isinstance(parent, str) or (iteration in self.patch_parents
                                                       and self.patch_parents[iteration] != parent):
                        raise ValueError("Patch retries must retain the selected working parent")
                    if iteration in self.frozen_parents and self.frozen_parents[iteration][0] != parent:
                        raise ValueError("Patch session disagrees with frozen working parent")
                    self.patch_parents[iteration] = parent
            elif event.event_type == "SessionCompleted" and payload.get("stage") == "proposal.patch":
                self.completed_patches.add(iteration)
            elif event.event_type == "EvaluationCompleted":
                evaluation = payload["evaluation"]
                rows = evaluation["observations"]
                if evaluation.get("purpose") == "train_before":
                    self.successful_train_before.discard(iteration)
                if not self._evaluation_complete(event.operation_id, evaluation):
                    self.invalid_evaluations.add(iteration)
                elif (evaluation.get("purpose") == "train_before" and rows
                      and all(row.get("disposition") == "success" for row in rows)):
                    self.successful_train_before.add(iteration)
            elif event.event_type == "IterationCompleted":
                if iteration in self.outcomes or iteration not in self.decisions:
                    raise ValueError("Iteration completion requires one parent selection decision")
                outcome = self.classify(iteration, accepted=payload.get("accepted") is True,
                                        outcome=payload.get("outcome"))
                if payload.get("parent_selection_outcome") != outcome:
                    raise ValueError("Recorded parent selection outcome disagrees with journal evidence")
                self.outcomes[iteration] = outcome
                if outcome == "accepted":
                    self.failure_count = 0
                elif outcome == "incumbent_patch_failure":
                    self.failure_count += 1
