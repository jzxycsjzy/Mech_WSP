from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from autosaddler.v2.core.domain import (
    Candidate, Case, Evaluation, JsonValue, PatchVerdict, canonical_json, sha256_digest,
)
from autosaddler.v2.core.parent_selection import validate_parent_selection


@dataclass(frozen=True, slots=True)
class TaskSelection:
    case_ids: tuple[str, ...]
    provenance: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not self.case_ids or len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("Task selections must contain unique case IDs")


class FixedTaskSelectionPolicy:
    def __init__(self, *, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("Task-selection batch size must be positive")
        self.batch_size = batch_size

    def select(self, cases: Sequence[Case], iteration: int) -> TaskSelection:
        if not cases:
            raise ValueError("Cannot select from an empty training set")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        start = (iteration * self.batch_size) % len(cases)
        selected = tuple(
            cases[(start + offset) % len(cases)].case_id for offset in range(min(self.batch_size, len(cases)))
        )
        return TaskSelection(
            case_ids=selected,
            provenance={"policy": "fixed", "iteration": iteration, "start": start},
        )


class EpochShuffledTaskSelectionPolicy:
    def __init__(self, *, batch_size: int, seed: int) -> None:
        if batch_size <= 0:
            raise ValueError("Task-selection batch size must be positive")
        self.batch_size = batch_size
        self.seed = seed

    def select(self, cases: Sequence[Case], iteration: int) -> TaskSelection:
        if not cases:
            raise ValueError("Cannot select from an empty training set")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        case_ids = tuple(case.case_id for case in cases)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("Epoch-shuffled training cases must have unique IDs")
        epoch = 0
        remaining = list(_epoch_order(case_ids, seed=self.seed, epoch=epoch))
        selected: tuple[str, ...] = ()
        selected_epoch = 0
        selected_order: tuple[str, ...] = ()
        selected_segments: tuple[dict[str, JsonValue], ...] = ()
        for current_iteration in range(iteration + 1):
            batch: list[str] = []
            batch_epoch = epoch
            batch_order = _epoch_order(case_ids, seed=self.seed, epoch=epoch)
            segments: dict[int, list[str]] = {}
            while len(batch) < min(self.batch_size, len(case_ids)):
                if not remaining:
                    epoch += 1
                    remaining = list(_epoch_order(case_ids, seed=self.seed, epoch=epoch))
                candidate_index = next(
                    index for index, candidate_id in enumerate(remaining) if candidate_id not in batch
                )
                candidate_id = remaining.pop(candidate_index)
                batch.append(candidate_id)
                segments.setdefault(epoch, []).append(candidate_id)
            if current_iteration == iteration:
                selected = tuple(batch)
                selected_epoch = batch_epoch
                selected_order = batch_order
                selected_segments = tuple(
                    {"epoch": segment_epoch, "case_ids": segment_case_ids}
                    for segment_epoch, segment_case_ids in segments.items()
                )
        return TaskSelection(
            case_ids=selected,
            provenance={
                "policy": "epoch_shuffled",
                "iteration": iteration,
                "seed": self.seed,
                "epoch": selected_epoch,
                "epoch_order": list(selected_order),
                "epoch_segments": list(selected_segments),
            },
        )


def _epoch_order(case_ids: tuple[str, ...], *, seed: int, epoch: int) -> tuple[str, ...]:
    order = list(case_ids)
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return tuple(order)


class MatchedValidStrictImprovement:
    def compare(self, parent: Evaluation, child: Evaluation) -> PatchVerdict:
        if parent.split != "train" or child.split != "train":
            raise ValueError("Acceptance may compare training evaluations only")
        if parent.requested_case_ids != child.requested_case_ids:
            raise ValueError("Parent and child must be evaluated on the identical ordered case set")
        parent_by_key = {(item.case_id, item.repetition): item for item in parent.observations}
        child_by_key = {(item.case_id, item.repetition): item for item in child.observations}
        if parent_by_key.keys() != child_by_key.keys():
            raise ValueError("Parent and child observations must have identical case/repetition keys")
        matched = [
            (key, parent_by_key[key], child_by_key[key])
            for key in sorted(parent_by_key)
            if parent_by_key[key].is_valid and child_by_key[key].is_valid
        ]
        if not matched:
            return PatchVerdict(
                before_score=None,
                after_score=None,
                compared_case_ids=(),
                accepted=False,
                reason="no matched valid observations",
            )
        before = sum(item.score for _, item, _ in matched if item.score is not None) / len(matched)
        after = sum(item.score for _, _, item in matched if item.score is not None) / len(matched)
        case_ids = tuple(dict.fromkeys(key[0] for key, _, _ in matched))
        accepted = after > before
        return PatchVerdict(
            before_score=before,
            after_score=after,
            compared_case_ids=case_ids,
            accepted=accepted,
            reason="strict matched-valid improvement" if accepted else "no strict matched-valid improvement",
        )


class CoverageSafeMatchedValidStrictImprovement:
    def compare(self, parent: Evaluation, child: Evaluation) -> PatchVerdict:
        verdict = MatchedValidStrictImprovement().compare(parent, child)
        parent_valid = {
            (observation.case_id, observation.repetition) for observation in parent.observations if observation.is_valid
        }
        child_valid = {
            (observation.case_id, observation.repetition) for observation in child.observations if observation.is_valid
        }
        lost = sorted(parent_valid - child_valid)
        if not lost:
            return verdict
        lost_case_ids = tuple(dict.fromkeys(case_id for case_id, _ in lost))
        return PatchVerdict(
            before_score=verdict.before_score,
            after_score=verdict.after_score,
            compared_case_ids=verdict.compared_case_ids,
            accepted=False,
            reason=f"child lost valid coverage for cases: {', '.join(lost_case_ids)}",
        )


@dataclass(frozen=True, slots=True)
class DevelopmentDecision:
    evaluate: bool
    reason: str


class FullOnAcceptDevelopment:
    def decide(self, verdict: PatchVerdict) -> DevelopmentDecision:
        return DevelopmentDecision(
            evaluate=verdict.accepted,
            reason="candidate accepted on training" if verdict.accepted else "candidate declined on training",
        )


def full_development_score(evaluation: Evaluation, case_ids: tuple[str, ...], repetitions: int) -> float:
    """Require every configured DEV observation before using an aggregate."""
    if evaluation.purpose != "development" or evaluation.split != "development":
        raise ValueError("full DEV acceptance requires a development evaluation")
    if evaluation.requested_case_ids != case_ids:
        raise ValueError("full DEV acceptance requires exactly the configured development cases")
    expected = {(case_id, repetition) for case_id in case_ids for repetition in range(repetitions)}
    actual = {(observation.case_id, observation.repetition) for observation in evaluation.observations}
    if not expected or actual != expected:
        raise ValueError("full DEV acceptance requires every configured case/repetition")
    if any(not observation.is_valid for observation in evaluation.observations):
        raise ValueError("full DEV acceptance requires all observations to be valid")
    score = evaluation.aggregate_score
    if score is None:
        raise ValueError("full DEV acceptance requires an aggregate score")
    return score


def development_improvement_verdict(
    incumbent: Evaluation,
    child: Evaluation | None,
    *,
    case_ids: tuple[str, ...],
    repetitions: int,
    prerequisite_failure: str | None = None,
    development_max_prompt_regression: int | None = None,
) -> PatchVerdict:
    validate_development_prompt_regression(development_max_prompt_regression, enabled=True)
    before = full_development_score(incumbent, case_ids, repetitions)
    before_passed = (full_development_prompt_count(incumbent, case_ids, repetitions)
                     if development_max_prompt_regression is not None else None)
    if child is None:
        return PatchVerdict(before, None, (), False,
                            prerequisite_failure or "mini-batch did not strictly improve; DEV skipped")
    if prerequisite_failure is not None:
        raise ValueError("Development evaluation cannot bypass a failed prerequisite")
    try:
        after = full_development_score(child, case_ids, repetitions)
        after_passed = (full_development_prompt_count(child, case_ids, repetitions)
                        if development_max_prompt_regression is not None else None)
    except ValueError as error:
        return PatchVerdict(before, None, (), False, str(error))
    if development_max_prompt_regression is not None:
        assert before_passed is not None and after_passed is not None
        accepted = after_passed >= before_passed - development_max_prompt_regression
        return PatchVerdict(
            before, after, case_ids, accepted,
            f"full DEV prompt count {after_passed} {'meets' if accepted else 'falls below'} "
            f"current accepted checkpoint {before_passed} minus {development_max_prompt_regression}",
        )
    accepted = after > before
    return PatchVerdict(
        before, after, case_ids, accepted,
        "strict full DEV improvement over current accepted checkpoint" if accepted
        else "no strict full DEV improvement over current accepted checkpoint",
    )


def validate_development_prompt_regression(value: int | None, *, enabled: bool) -> None:
    if value is not None:
        if type(value) is not int or value < 0:
            raise ValueError("development_max_prompt_regression must be null or a nonnegative integer")
        if not enabled:
            raise ValueError("Development prompt regression policy requires full DEV acceptance")


def full_development_prompt_count(evaluation: Evaluation, case_ids: tuple[str, ...], repetitions: int) -> int:
    """Count complete binary official prompts, with no fractional-score tolerance."""
    full_development_score(evaluation, case_ids, repetitions)
    if repetitions != 1:
        raise ValueError("Development prompt regression policy requires exactly one repetition")
    if any(row.score not in (0.0, 1.0) or (row.score == 1.0) != (row.disposition == "success")
           for row in evaluation.observations):
        raise ValueError("Development prompt regression policy requires binary official prompt scores")
    return sum(row.score == 1.0 for row in evaluation.observations)


def validate_initial_protection(
    case_ids: tuple[str, ...], evaluation_id: str | None, *,
    training_case_ids: tuple[str, ...], enabled: bool,
) -> None:
    if (not isinstance(case_ids, tuple) or any(not isinstance(case_id, str) or not case_id for case_id in case_ids)
            or tuple(sorted(set(case_ids))) != case_ids or not set(case_ids) <= set(training_case_ids)):
        raise ValueError("Initial protection requires unique sorted TRAIN case IDs")
    if bool(case_ids) != (evaluation_id is not None):
        raise ValueError("Initial protection requires both case IDs and a pinned evaluation identity")
    if case_ids and (not enabled or not isinstance(evaluation_id, str) or not evaluation_id):
        raise ValueError("Initial protection requires training protection and a pinned evaluation identity")


@dataclass(frozen=True, slots=True)
class TrainingProtectionDecision:
    accepted: bool
    reason: str


def evaluation_evaluator_fingerprint(evaluation: Evaluation) -> str:
    """Recover the evaluator identity explicitly and verify its observation receipts."""
    fingerprints: set[str] = set()
    for observation in evaluation.observations:
        fingerprint = observation.metadata.get("evaluator")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Training protection requires an explicit evaluator fingerprint")
        identity = sha256_digest(canonical_json({
            "candidate_id": observation.candidate_id,
            "case_id": observation.case_id,
            "repetition": observation.repetition,
            "evaluator_fingerprint": fingerprint,
        }))
        if observation.observation_id != identity:
            raise ValueError("Training protection evaluator fingerprint disagrees with observation identity")
        fingerprints.add(fingerprint)
    if len(fingerprints) != 1:
        raise ValueError("Training protection requires one consistent evaluator fingerprint")
    return next(iter(fingerprints))


def training_protection_decision(
    evaluation: Evaluation | None, *, candidate_id: str, case_ids: tuple[str, ...],
    repetitions: int, iteration: int, target_case_ids: tuple[str, ...] = (),
    max_failures: int = 0,
) -> TrainingProtectionDecision:
    """Require exact, valid, same-candidate successes; subset means are insufficient."""
    if evaluation is None:
        return TrainingProtectionDecision(False, "training protection was not evaluated")
    if (evaluation.purpose != "train_protection" or evaluation.split != "train"
            or evaluation.candidate_id != candidate_id or evaluation.iteration != iteration):
        return TrainingProtectionDecision(False, "training protection evaluation identity mismatch")
    if not case_ids or evaluation.requested_case_ids != case_ids:
        return TrainingProtectionDecision(False, "training protection requires exactly the frozen cases and target")
    expected = {(case_id, repetition) for case_id in case_ids for repetition in range(repetitions)}
    actual = {(observation.case_id, observation.repetition) for observation in evaluation.observations}
    if not expected or actual != expected or len(evaluation.observations) != len(expected):
        return TrainingProtectionDecision(False, "training protection requires every case/repetition")
    if type(max_failures) is not int or max_failures < 0 or not set(target_case_ids) <= set(case_ids):
        raise ValueError("Invalid training protection failure allowance or targets")
    if target_case_ids:
        if any(not row.is_valid or row.score not in (0.0, 1.0)
               or (row.score == 1.0) != (row.disposition == "success")
               for row in evaluation.observations):
            return TrainingProtectionDecision(False, "history protection requires valid binary official observations")
        failed = {row.case_id for row in evaluation.observations if row.score != 1.0}
        if failed & set(target_case_ids):
            return TrainingProtectionDecision(False, "mandatory target did not pass")
        count = len(failed - set(target_case_ids))
        return TrainingProtectionDecision(count <= max_failures,
            f"historical failed prompts {count} {'meet' if count <= max_failures else 'exceed'} allowance {max_failures}; target passes")
    if any(not observation.is_valid or observation.disposition != "success" or observation.score != 1.0
           for observation in evaluation.observations):
        return TrainingProtectionDecision(False, "protected training cases or target did not all pass")
    return TrainingProtectionDecision(True, "all protected training cases and target pass")


def history_acceptance_verdict(training: PatchVerdict, protection: TrainingProtectionDecision) -> PatchVerdict:
    return PatchVerdict(training.before_score, training.after_score, training.compared_case_ids,
                        training.accepted and protection.accepted,
                        protection.reason if training.accepted else training.reason)


def validate_history_policy(*, enabled: bool, max_failures: int, protect_skipped: bool,
                            training_protection: bool, development_gate: bool, window_size: int | None = None) -> None:
    if type(enabled) is not bool or type(protect_skipped) is not bool:
        raise ValueError("History acceptance and skip protection must be booleans")
    if type(max_failures) is not int or max_failures < 0:
        raise ValueError("training_protection_max_failures must be a nonnegative integer")
    if window_size is not None and (type(window_size) is not int or window_size < 1 or not enabled):
        raise ValueError("training_protection_window_size requires history-only acceptance and a positive integer")
    if enabled and (not training_protection or development_gate):
        raise ValueError("History-only acceptance requires training protection and no DEV gate")
    if not enabled and (max_failures != 0 or protect_skipped):
        raise ValueError("History failure allowance and skipped protection require history-only acceptance")


class MeanDevelopmentRanking:
    def select(self, candidates: Sequence[tuple[Candidate, Evaluation]]) -> tuple[Candidate, Evaluation]:
        if not candidates:
            raise ValueError("Ranking requires at least one development-evaluated candidate")
        for _, evaluation in candidates:
            if evaluation.split != "development" or evaluation.aggregate_score is None:
                raise ValueError("Ranking requires valid development aggregates")
        _, selected = max(
            enumerate(candidates),
            key=lambda indexed: (
                indexed[1][1].aggregate_score if indexed[1][1].aggregate_score is not None else float("-inf"),
                indexed[0],
            ),
        )
        return selected


class CoverageFirstMeanDevelopmentRanking:
    def select(self, candidates: Sequence[tuple[Candidate, Evaluation]]) -> tuple[Candidate, Evaluation]:
        if not candidates:
            raise ValueError("Ranking requires at least one development-evaluated candidate")
        for _, evaluation in candidates:
            if evaluation.split != "development" or evaluation.aggregate_score is None:
                raise ValueError("Ranking requires valid development aggregates")
        _, selected = max(
            enumerate(candidates),
            key=lambda indexed: (
                indexed[1][1].valid_rollouts,
                indexed[1][1].aggregate_score if indexed[1][1].aggregate_score is not None else float("-inf"),
                indexed[0],
            ),
        )
        return selected


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    max_rollouts: int
    max_iterations: int

    def __post_init__(self) -> None:
        if self.max_rollouts <= 0 or self.max_iterations <= 0:
            raise ValueError("Budget limits must be positive")

    def allows_iteration(self, *, iteration: int, attempted_rollouts: int) -> bool:
        return iteration < self.max_iterations and attempted_rollouts < self.max_rollouts


@dataclass(frozen=True, slots=True)
class PolicyBundle:
    task_selection: FixedTaskSelectionPolicy | EpochShuffledTaskSelectionPolicy
    acceptance: MatchedValidStrictImprovement | CoverageSafeMatchedValidStrictImprovement
    development: FullOnAcceptDevelopment
    ranking: MeanDevelopmentRanking | CoverageFirstMeanDevelopmentRanking
    budget: BudgetPolicy
    require_development_improvement: bool = False
    require_training_protection: bool = False
    development_max_prompt_regression: int | None = None
    parent_selection_mode: str = "every_case"
    parent_selection_failure_threshold: int = 5
    history_only_acceptance: bool = False
    training_protection_max_failures: int = 0
    protect_skipped_cases: bool = False
    training_protection_window_size: int | None = None

    def __post_init__(self) -> None:
        validate_history_policy(enabled=self.history_only_acceptance,
            max_failures=self.training_protection_max_failures, protect_skipped=self.protect_skipped_cases,
            training_protection=self.require_training_protection,
            development_gate=self.require_development_improvement, window_size=self.training_protection_window_size)
        validate_parent_selection(
            self.parent_selection_mode, self.parent_selection_failure_threshold,
            development_gate=self.require_development_improvement or self.history_only_acceptance,
        )
        if self.require_training_protection and not (self.require_development_improvement or self.history_only_acceptance):
            raise ValueError("Training protection requires development improvement acceptance")
        validate_development_prompt_regression(
            self.development_max_prompt_regression, enabled=self.require_development_improvement,
        )


def validate_initial_protection_order(order: tuple[str, ...], initial: tuple[str, ...],
                                      window_size: int | None) -> None:
    if (not isinstance(order, tuple) or any(not isinstance(x, str) or not x for x in order)
            or len(set(order)) != len(order)):
        raise ValueError("Initial protection order must contain unique case IDs")
    if window_size is None:
        if order:
            raise ValueError("Initial protection order requires a protection window")
    elif set(order) != set(initial):
        raise ValueError("Initial protection order must cover the exact pinned initial pool")


def extend_protection_history(history: tuple[str, ...], targets: tuple[str, ...],
                              window_size: int | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Append once on formal evidence; age by first addition, never by pass/fail score."""
    history = history + tuple(case_id for case_id in targets if case_id not in history)
    active = history if window_size is None else history[-window_size:]
    return history, tuple(sorted(active))
