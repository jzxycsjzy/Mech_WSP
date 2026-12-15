"""Exercise the real provider/tool/weight boundary with a scripted editor only."""

import asyncio
import json
import sys
from dataclasses import asdict, replace

import pytest
import torch

from test_evolution import api, host, child_from_current, TRAIN_IDS


def prepare_request(api, host, monkeypatch, suffix="one"):
    from lrp_editing.research import ResearchTools
    from lrp_editing.evaluation import record

    monkeypatch.setattr("lrp_editing.evolution.provider.experiment_tools", lambda _: ResearchTools)
    config = replace(host.config,
        editor=replace(host.config.editor, max_cases_per_pass=1, research_protocol=True,
                       numeric_python=sys.executable))
    host.config = config
    host.settings = replace(host.settings, editing=config, batch_size=1,
                            require_development_improvement=True,
                            require_training_protection=True, editor_transport="copilot")
    seed = host.space.seed()
    host.weights.edit_weight("weight", "set", 1, "accepted history", [[0, 1], [1, 2]])
    incumbent = child_from_current(api, host, seed, 0)
    host.space.checkout(incumbent.candidate_id)
    target = host.dataset.select(TRAIN_IDS[:1])
    rows = [record(c, g, host.evaluator.score(c, g.response))
            for c, g in zip(target, host.backend.generate(target), strict=True)]
    evidence = host.store.write_json("evidence/repair-provider.json",
        {"candidate_id": incumbent.candidate_id, "records": rows}, kind="training-evidence")
    frozen = dict(schema_version="autosaddler-training-protection/v1",
                  transaction_id="tiny:iteration:1:repair", iteration=1,
                  incumbent_candidate_id=incumbent.candidate_id,
                  incumbent_development_evaluation_id="dev-before",
                  working_parent_candidate_id=incumbent.candidate_id,
                  target_case_ids=list(TRAIN_IDS[:1]), protected_case_ids=[TRAIN_IDS[1]])
    from lrp_editing.evolution.runtime import EditingPromptPack
    spec = EditingPromptPack(host).session("diagnose_patch", dict(
        iteration=1, candidate_ids=[incumbent.candidate_id], train_case_ids=list(TRAIN_IDS[:1]),
        evidence=asdict(evidence), repair_transaction=frozen))
    return api.SessionRequest(suffix, suffix, spec, host.store.run_dir / suffix, 120), incumbent


def test_provider_repairs_live_then_restores_accepted_incumbent(api, host, monkeypatch):
    from lrp_editing.agent import EditorResult
    request, incumbent = prepare_request(api, host, monkeypatch)

    async def editor(config, content, tools, *args, **kwargs):
        supplied = json.loads(content[0]["text"])
        assert "protected" in supplied["acceptance"]
        assert "optional no-regression" not in supplied["acceptance"]
        assert tools.repair_context.active_case_ids == [TRAIN_IDS[0]]
        tools.weights.edit_weight("weight", "set", 1, "fix X", [[0, 1], [0, 1]])
        tools.weights.edit_weight("weight", "set", 0, "break A", [[0, 1], [1, 2]])
        tools.evaluate_cases([TRAIN_IDS[0]], "edited")
        assert not tools.submitted
        assert tools.accessible_ids == set(TRAIN_IDS[:2])
        assert tools.baseline[TRAIN_IDS[1]]["score"]["strict_prompt"]
        tools.weights.edit_weight("weight", "set", 1, "repair A", [[0, 1], [1, 2]])
        tools.evaluate_cases([TRAIN_IDS[0]], "edited")
        assert not tools.submitted
        tools.evaluate_cases([TRAIN_IDS[1]], "edited")
        assert tools.submitted
        return EditorResult("completed", "compatible", 3, 3, 3)

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", editor)
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "completed", result.error
    tensor = host.space._blob(result.structured_output["updates"]["weight"])
    assert tensor[0, :2].tolist() == [1, 1]
    assert host.space.capture() == host.space.components(incumbent.candidate_id)
    assert host.backend.model.weight[0, :2].tolist() == [0, 1]


def test_provider_retry_preserves_constraints_and_failure_restores_incumbent(api, host, monkeypatch):
    from lrp_editing.agent import EditorResult
    request, incumbent = prepare_request(api, host, monkeypatch)

    async def interrupted(config, content, tools, *args, **kwargs):
        tools.weights.edit_weight("weight", "set", 1, "fix X", [[0, 1], [0, 1]])
        tools.weights.edit_weight("weight", "set", 0, "break A", [[0, 1], [1, 2]])
        tools.dispatch("evaluate_cases", {"case_ids": [TRAIN_IDS[0]], "variant": "edited"})
        assert tools.accessible_ids == set(TRAIN_IDS[:2])
        raise RuntimeError("interrupted after counterexample")

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", interrupted)
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "failed" and "interrupted" in result.error
    assert host.space.capture() == host.space.components(incumbent.candidate_id)

    async def retry(config, content, tools, *args, **kwargs):
        assert tools.repair_context.active_case_ids == list(TRAIN_IDS[:2])
        assert tools.repair_budget.spent("tool") == 1
        assert tools.accessible_ids == set(TRAIN_IDS[:2])
        assert tools.baseline[TRAIN_IDS[1]]["score"]["strict_prompt"]
        tools.weights.edit_weight("weight", "set", 1, "fix without interference", [[0, 1], [0, 1]])
        for key in TRAIN_IDS[:2]:
            tools.evaluate_cases([key], "edited")
        return EditorResult("completed", "compatible retry", 1, 2, 2)

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", retry)
    retry_request = replace(request, session_id="two", workspace=host.store.run_dir / "two")
    retried = asyncio.run(api.AstraProvider(host).run(retry_request))
    assert retried.status == "completed", retried.error
    assert retried.structured_output["updates"]
    assert host.space.capture() == host.space.components(incumbent.candidate_id)


def test_shared_budget_exhaustion_returns_unresolved_noop_not_partial_patch(api, host, monkeypatch):
    from lrp_editing.agent import EditorResult
    request, incumbent = prepare_request(api, host, monkeypatch)
    host.config = replace(host.config, editor=replace(host.config.editor, max_forward_passes=1))
    host.settings = replace(host.settings, editing=host.config)

    async def editor(config, content, tools, *args, **kwargs):
        tools.weights.edit_weight("weight", "set", 1, "local fix", [[0, 1], [0, 1]])
        tools.evaluate_cases([TRAIN_IDS[0]], "edited")
        return EditorResult("completed", "no remaining guard budget", 1, 1, 1)

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", editor)
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "completed", result.error
    assert result.structured_output["updates"] == {}
    assert host.space.capture() == host.space.components(incumbent.candidate_id)


def test_preparation_failure_restores_incumbent_even_before_tools_exist(api, host, monkeypatch):
    request, incumbent = prepare_request(api, host, monkeypatch)
    def broken(*args, **kwargs):
        raise RuntimeError("anchor preparation failed")
    monkeypatch.setattr(host, "attributions", broken)
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "failed" and "anchor preparation" in result.error
    assert host.space.capture() == host.space.components(incumbent.candidate_id)


def test_persisted_official_search_retry_records_actual_baseline_route(api, host, monkeypatch):
    from contextlib import ExitStack, contextmanager
    from lrp_editing.agent import EditorResult
    from lrp_editing.evolution.provider import CountedBackend
    from lrp_editing.evolution.repair import RepairContext
    from lrp_editing.evolution.space import EvolutionWeightStore
    request, incumbent = prepare_request(api, host, monkeypatch)
    host.config = replace(host.config, model=replace(host.config.model, shared_lrp=True))
    host.settings = replace(host.settings, editing=host.config)
    context = json.loads(request.spec.workspace_files["session_context.json"])
    weights = EvolutionWeightStore(host.backend.model, host.backend.identity,
                                   host.store.run_dir / "preparation", host.config.weights)
    with ExitStack() as routes:
        repair = RepairContext(host, context["repair_transaction"], weights,
                               CountedBackend(host.backend, float("inf")), routes, None)
        repair.state["force_official_search"] = True
        repair._save()
    @contextmanager
    def baseline(host, rows, counted):
        yield dict(records=rows, official_records=rows, transformers_records=rows,
                   route="transformers", fallback_reason=None)
    observed = []
    def measurement(host, parent_id, rows, attributions, **kwargs):
        observed.append(kwargs)
        assert kwargs["search_backend"] == "vllm"
        from autosaddler.v2.core.domain import ArtifactRef
        receipt = host.read_artifact(ArtifactRef(**kwargs["baseline_ref"]))
        assert receipt["route"] == "vllm"
        assert receipt["records"] == rows
        assert receipt["fallback_reason"] == "Persisted official-decoder repair route"
    async def editor(*args, **kwargs):
        return EditorResult("completed", "no compatible proposal", 1, 0, 0)
    monkeypatch.setattr("lrp_editing.evolution.generation_routing.editing_baseline", baseline)
    monkeypatch.setattr("lrp_editing.evolution.lrp_measurements.record_editing_attribution", measurement)
    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", editor)
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "completed", result.error
    assert len(observed) == 1
    assert result.structured_output["updates"] == {}
    assert host.space.capture() == host.space.components(incumbent.candidate_id)
