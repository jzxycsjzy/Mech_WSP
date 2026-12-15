"""Batch generation must preserve authorization, durable attempts and error handling."""

import asyncio
from dataclasses import replace

import pytest
import test_evolution as evolution_fixtures
from test_evolution import (
    TRAIN_IDS,
    ScriptedEvolution,
    TinyBackend,
    TinyEvaluator,
)

api = evolution_fixtures.api
host = evolution_fixtures.host


class PrefetchBackend(TinyBackend):
    def __init__(self):
        super().__init__()
        self.batches = []
        self.pending = {}
        self.prefetch_error = None

    def prefetch(self, cases):
        self.batches.append(tuple(case.case_id for case in cases))
        if self.prefetch_error:
            raise self.prefetch_error
        self.pending.update({row.case_id: row for row in super().generate(cases)})

    def generate(self, cases):
        # Fail visibly if the evaluator bypasses its promised batch or requests a holdout.
        if any(case.case_id not in self.pending for case in cases):
            raise RuntimeError("Generation did not use an authorized prefetched batch")
        return [self.pending[case.case_id] for case in cases]


@pytest.fixture
def batch_host(api, host):
    return api.EditingHost(
        host.settings,
        host.manifest,
        host.store.run_dir,
        PrefetchBackend(),
        TinyEvaluator(),
    )


def evaluate_train(api, host, operation="batch-test"):
    engine = host.build_engine(ScriptedEvolution(api, host))
    return asyncio.run(
        engine._ensure_evaluation(
            logical_operation_id=operation,
            candidate=host.space.seed(),
            cases=engine.scenario.train_cases[:3],
            purpose="train_before",
            iteration=0,
        )
    )


def test_evaluator_batches_authorized_cases_and_persists_each_attempt(api, batch_host):
    result = evaluate_train(api, batch_host)

    assert batch_host.backend.batches == [("train-0", "train-1", "train-2")]
    assert [row.case_id for row in result.observations] == ["train-0", "train-1", "train-2"]
    assert [row.disposition for row in result.observations] == ["task_failure"] * 3
    assert len(batch_host.store.events_of_type("EvaluationAttemptCompleted")) == 3
    assert sum(row.cost.rollouts for row in result.observations) == 3
    assert all("generation" in batch_host.read_artifact(row.output) for row in result.observations)


def test_prefetch_skips_completed_attempts_after_interruption(api, batch_host):
    def interrupt(event):
        if event.event_type == "EvaluationAttemptCompleted":
            raise RuntimeError("stop after first durable case")

    batch_host.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="first durable case"):
        evaluate_train(api, batch_host)
    batch_host.store.transition_hook = None
    batch_host.backend.batches.clear()
    batch_host.backend.pending.clear()

    result = evaluate_train(api, batch_host)

    assert batch_host.backend.batches == [("train-1", "train-2")]
    assert len(batch_host.store.events_of_type("EvaluationAttemptStarted")) == 3
    assert len(result.observations) == 3
    batch_host.backend.batches.clear()
    assert evaluate_train(api, batch_host) == result
    assert batch_host.backend.batches == []


def test_training_guard_prefetches_full_training_set_once_and_reuses_cache(api, batch_host):
    batch_host.config = replace(
        batch_host.config, editor=replace(batch_host.config.editor, research_protocol=True)
    )
    batch_host.settings = replace(batch_host.settings, editing=batch_host.config)

    result = evaluate_train(api, batch_host)

    assert batch_host.backend.batches == [TRAIN_IDS]
    assert sum(row.cost.rollouts for row in result.observations) == len(TRAIN_IDS)
    assert all(row.disposition == "task_failure" for row in result.observations)
    ref, guard, rollouts = batch_host.training_guard(batch_host.seed_id)
    assert [row["case_id"] for row in guard["records"]] == list(TRAIN_IDS)
    assert rollouts == 0
    assert batch_host.read_artifact(ref) == guard
    assert batch_host.backend.batches == [TRAIN_IDS]


@pytest.mark.parametrize("unauthorized", [False, True])
def test_test_gate_rejects_before_any_prefetch(api, batch_host, unauthorized):
    engine = batch_host.build_engine(ScriptedEvolution(api, batch_host))
    cases = engine.scenario.test_cases
    if unauthorized:
        cases = (replace(cases[0], case_id="train-0"),)

    with pytest.raises(ValueError, match="locked|unauthorized"):
        asyncio.run(
            engine._ensure_evaluation(
                logical_operation_id="forbidden-test",
                candidate=batch_host.space.seed(),
                cases=cases,
                purpose="test",
                iteration=0,
            )
        )
    assert batch_host.backend.batches == []
    assert not batch_host.store.events_of_type("EvaluationAttemptStarted")


def test_prefetch_failure_propagates_without_fabricated_rows(api, batch_host):
    batch_host.backend.prefetch_error = RuntimeError("inference server failed")

    with pytest.raises(RuntimeError, match="inference server failed"):
        evaluate_train(api, batch_host)
    assert not batch_host.store.events_of_type("EvaluationAttemptCompleted")
    assert not batch_host.store.events_of_type("EvaluationCompleted")


def test_training_guard_prefetch_failure_does_not_publish_error_cache(api, batch_host):
    batch_host.backend.prefetch_error = RuntimeError("inference server failed")

    with pytest.raises(RuntimeError, match="inference server failed"):
        batch_host.training_guard(batch_host.seed_id)
    assert not list((batch_host.store.run_dir / "training_guards").glob("*.ref.json"))


def test_evaluator_fingerprint_distinguishes_backend_and_model_options(api, host, tmp_path):
    changed_settings = replace(
        host.settings,
        editing=replace(host.config, model=replace(host.config.model, backend="vllm")),
    )
    changed_options = replace(
        host.settings,
        editing=replace(host.config, model=replace(host.config.model, dtype="bfloat16")),
    )
    alternative = api.EditingHost(
        changed_settings, host.manifest, tmp_path / "other-backend", TinyBackend(), TinyEvaluator()
    )
    options = api.EditingHost(
        changed_options, host.manifest, tmp_path / "other-options", TinyBackend(), TinyEvaluator()
    )

    assert len({host.fingerprint, alternative.fingerprint, options.fingerprint}) == 3
