"""Exercise a real engine/weight-space DAG across a completed-prefix backend cutover."""

# ruff: noqa: F811 -- pytest injects imported fixture functions by parameter name.

import json
import shutil
from dataclasses import replace

import pytest
import torch
from test_evolution import UPSTREAM, TinyEvaluator, api  # noqa: F401

from lrp_editing.config import Config, DataConfig, EditorConfig, ModelConfig, WeightConfig
from lrp_editing.evaluation import Generation
from lrp_editing.evolution.settings import EvolutionSettings


class BranchBackend:
    identity = "synthetic-independent-tensor-branches"

    def __init__(self, shared=False):
        self.shared = shared
        self.model = torch.nn.Module()
        for name in ("left", "right", "extra"):
            self.model.register_parameter(name, torch.nn.Parameter(torch.zeros(1, 1)))
        self.calls = []

    def generate(self, cases):
        values = {name: float(value.item()) for name, value in self.model.named_parameters()}
        total = sum(values.values())
        result = []
        for case in cases:
            self.calls.append(case.case_id)
            if case.case_id.startswith("train-"):
                passed = values[case.case_id.removeprefix("train-")] > 0
            elif case.case_id.startswith("dev-"):
                passed = total >= int(case.case_id.removeprefix("dev-")) + 1
            else:
                passed = total >= 4
            text = "PASS" if passed else "FAIL"
            result.append(
                Generation(
                    case.case_id,
                    text,
                    text,
                    1,
                    "eos",
                    "",
                    (1 if passed else 2,),
                    {
                        "backend": "vllm",
                        "protocol": "shared-tf-lrp/v1" if self.shared else "hybrid-vllm/v1",
                    },
                )
            )
        return result

    def reload_weights(self, revision):
        return {"revision": revision}


class BranchProvider:
    def __init__(self, host):
        self.host = host
        self.requests = []

    async def run(self, request):
        from autosaddler.v2.core.domain import Cost
        from autosaddler.v2.core.run_state import RunState
        from autosaddler.v2.prompting.models import SessionResult

        context = json.loads(request.spec.workspace_files["session_context.json"])
        self.requests.append((request.spec.kind, context))
        iteration = context["iteration"]
        if request.spec.kind == "evolve":
            accepted = RunState.replay(self.host.store.events()).accepted_candidate_ids
            assert context["candidate_ids"] == list(accepted)
            parents = [accepted[0]] if iteration < 2 else list(accepted[1:3])
            value = {
                "schema_version": "autosaddler-evolution/v1",
                "parent_ids": parents,
                "component_sources": {} if iteration < 2 else {"right": parents[1]},
                "rationale": "Compose independent whole-tensor branches after import.",
            }
            self.host.space.validate_selection(value, accepted)
        elif request.spec.kind == "reflect":
            value = {
                "schema_version": "autosaddler-reflection/v1",
                "lessons": [
                    {
                        "scope": "global",
                        "statement": "Preserve the accepted components.",
                        "evidence_case_ids": context["train_case_ids"],
                    }
                ],
            }
        else:
            parent_id = context["candidate_ids"][0]
            self.host.space.checkout(parent_id)
            parent = self.host.space.components(parent_id)
            name, number = (("left", 1), ("right", 2), ("extra", 1))[iteration]
            self.host.weights.edit_weight(name, "set", number, "Synthetic DAG intervention")
            current = self.host.space.capture()
            value = {
                "schema_version": "autosaddler-diagnosis-patch/v1",
                "updates": {
                    name: digest for name, digest in current.items() if digest != parent[name]
                },
                "diagnosis": "Deterministic tensor edit; no remote editor used.",
            }
        return SessionResult("completed", value, json.dumps(value), (), (), Cost())


def test_imported_pool_composes_then_mutates_without_rewriting_dag_or_acceptance(api, tmp_path):
    from autosaddler.v2.core.run_state import RunState
    from autosaddler.v2.storage.local import LocalRunStore

    train = ("train-left", "train-right", "train-extra")
    development = tuple(f"dev-{index}" for index in range(4))
    source_data = tmp_path / "input.jsonl"
    source_data.write_text(
        "".join(
            json.dumps(
                {
                    "key": case_id,
                    "prompt": f"{case_id}: say PASS.",
                    "instruction_id_list": ["synthetic:pass"],
                    "kwargs": [{}],
                }
            )
            + "\n"
            for case_id in (*train, *development, "test")
        )
    )
    config = Config(
        data=DataConfig(path=str(source_data), edit_case_ids=train),
        model=ModelConfig(backend="vllm"),
        editor=EditorConfig(prompt_template="legacy", max_cases_per_pass=1),
        weights=WeightConfig(),
    )
    settings = EvolutionSettings(
        config_path=tmp_path / "config.json",
        editing=config,
        autosaddler_root=UPSTREAM,
        manifest_path=tmp_path / "manifest.json",
        run_root=tmp_path / "runs",
        artifact_root=None,
        epochs=1,
        batch_size=1,
        seed=42,
        threads=1,
        session_timeout_seconds=120,
        session_retries=0,
        training_batches=tuple((case_id,) for case_id in train),
        require_development_improvement=True,
    )
    manifest = {
        "splits": {"train": list(train), "development": list(development), "test": ["test"]},
        "source_hashes": {},
    }
    source = api.EditingHost(
        settings, manifest, tmp_path / "old/epoch1", BranchBackend(), TinyEvaluator()
    )

    def pause_at_cutover(event):
        if event.event_type == "IterationStarted" and event.payload["iteration"] == 2:
            raise RuntimeError("Injected completed-prefix cutover")

    source.store.transition_hook = pause_at_cutover
    with pytest.raises(RuntimeError, match="completed-prefix cutover"):
        source.build_engine(BranchProvider(source)).run()
    original_events = source.store.events_path.read_bytes()
    boundary = next(
        index
        for index, event in enumerate(source.store.events())
        if event.event_type == "IterationStarted" and event.payload["iteration"] == 2
    )
    prefix = b"".join(original_events.splitlines(keepends=True)[:boundary])
    old_state = RunState.replay(source.store.events()[:boundary])
    seed_id, left_id, right_id = old_state.accepted_candidate_ids
    assert old_state.candidates[left_id].parent_ids == (seed_id,)
    assert old_state.candidates[right_id].parent_ids == (seed_id,)
    assert old_state.current_accepted_candidate_id == right_id
    assert old_state.accepted_development_evaluations[right_id].aggregate_score == 0.5

    # This reproduces the migration's byte-preserved event prefix and immutable
    # candidate/blob import, while allowing fresh resolved backend metadata.
    target = tmp_path / "shared/epoch1"
    shutil.copytree(
        source.store.run_dir,
        target,
        ignore=shutil.ignore_patterns("resolved", "resolved_config.yaml", "runtime"),
    )
    (target / "events.jsonl").write_bytes(prefix)
    imported_store = LocalRunStore(run_dir=target, run_id="epoch1")
    imported_store.refresh_projections()
    imported_store.validate_integrity()
    assert RunState.replay(imported_store.events()) == old_state

    shared_config = replace(config, model=replace(config.model, shared_lrp=True))
    shared_settings = replace(settings, editing=shared_config)
    host = api.EditingHost(shared_settings, manifest, target, BranchBackend(True), TinyEvaluator())
    provider = BranchProvider(host)
    result = host.build_engine(provider).run()
    state = RunState.replay(host.store.events())
    compositions = [
        event
        for event in host.store.events_of_type("CandidateFinalized")
        if event.payload.get("kind") == "composition"
    ]
    assert len(compositions) == 1
    composed_id = compositions[0].payload["candidate"]["candidate_id"]
    child_id = result.selected_candidate_id
    assert state.candidates[composed_id].parent_ids == (left_id, right_id)
    assert state.candidates[child_id].parent_ids == (composed_id,)
    assert state.accepted_candidate_ids == (seed_id, left_id, right_id, child_id)
    assert composed_id not in state.accepted_candidate_ids
    assert len(state.candidates) == 5
    assert result.test_score == 1

    composition = host.space.components(composed_id)
    assert composition["left"] == host.space.components(left_id)["left"]
    assert composition["right"] == host.space.components(right_id)["right"]
    assert composition["extra"] == "base"
    host.space.checkout(child_id)
    assert [
        float(getattr(host.backend.model, name).item()) for name in ("left", "right", "extra")
    ] == [1, 2, 1]
    acceptance = next(
        event
        for event in host.store.events_of_type("AcceptanceDecided")
        if event.payload["iteration"] == 2
    )
    assert acceptance.payload["parent_candidate_id"] == composed_id
    assert acceptance.payload["child_candidate_id"] == child_id
    assert acceptance.payload["verdict"]["accepted"] is True
    gate = next(
        event
        for event in host.store.events_of_type("DevelopmentAcceptanceDecided")
        if event.payload["iteration"] == 2
    )
    assert gate.payload["incumbent_candidate_id"] == right_id
    assert gate.payload["candidate_id"] == child_id
    assert gate.payload["verdict"]["accepted"] is True
    evaluations = [value for value in state.evaluations.values() if value.iteration == 2]
    for purpose, identity in (("train_before", composed_id), ("train_after", child_id)):
        evaluation = next(value for value in evaluations if value.purpose == purpose)
        assert evaluation.candidate_id == identity
        assert all(
            row.metadata["generation_provenance"]["backend"] == "vllm"
            for row in evaluation.observations
        )
    assert [context["iteration"] for kind, context in provider.requests if kind == "evolve"] == [2]
    host.store.validate_integrity()
    assert host.store.events_path.read_bytes().startswith(prefix)
    assert source.store.events_path.read_bytes() == original_events

    completed_events = host.store.events_path.read_bytes()
    resumed = api.EditingHost(
        shared_settings, manifest, target, BranchBackend(True), TinyEvaluator()
    )
    resumed_provider = BranchProvider(resumed)
    assert resumed.build_engine(resumed_provider).run() == result
    assert not resumed.backend.calls and not resumed_provider.requests
    assert RunState.replay(resumed.store.events()) == state
    assert resumed.store.events_path.read_bytes() == completed_events
