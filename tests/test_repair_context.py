"""Live regression checks must never move the session's weight baseline."""

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from test_evolution import api, host, TRAIN_IDS


def make_context(host, tmp_path, protected=()):
    from contextlib import ExitStack
    from lrp_editing.evolution.repair import RepairContext
    from lrp_editing.evolution.space import EvolutionWeightStore
    from lrp_editing.evolution.provider import CountedBackend

    seed = host.space.seed()
    frozen = dict(
        schema_version="autosaddler-training-protection/v1",
        transaction_id="tiny:iteration:0:repair", iteration=0,
        incumbent_candidate_id=seed.candidate_id,
        incumbent_development_evaluation_id="dev-before",
        working_parent_candidate_id=seed.candidate_id,
        target_case_ids=[TRAIN_IDS[0]], protected_case_ids=list(protected),
    )
    weights = EvolutionWeightStore(host.backend.model, host.backend.identity,
                                  tmp_path / "session", host.config.weights)
    routes = ExitStack()
    context = RepairContext(host, frozen, weights,
                            CountedBackend(host.backend, float("inf")),
                            routes, None)
    return context, weights, routes, frozen


class GrowingTools:
    edited_attribution = None

    def __init__(self):
        self.additions = []

    def ensure_cases(self, cases, parent_records, parent_attributions):
        self.additions.append((cases, parent_records, parent_attributions))


def test_guard_accumulates_counterexamples_and_keeps_parent_baselines(api, host, tmp_path):
    from lrp_editing.evolution.repair import RepairContext
    context, weights, routes, frozen = make_context(host, tmp_path, TRAIN_IDS[1:3])
    tools = GrowingTools()
    # One weight version fixes X and B, but A still fails.
    weights.edit_weight("weight", "set", 1, "fix target", [[0, 1], [0, 1]])
    weights.edit_weight("weight", "set", 1, "keep B", [[0, 1], [2, 3]])
    before = host.backend.model.weight.detach().clone()
    result = context.guard_current(tools, [])
    assert not result["accepted"]
    assert context.active_case_ids == [TRAIN_IDS[0], TRAIN_IDS[1]]
    assert tools.additions[0][1][0]["generation"]["response"] == "FAIL"
    assert torch.equal(before, host.backend.model.weight)

    # Repair A breaks B. Both A and B remain mandatory, even when later repaired.
    weights.edit_weight("weight", "set", 1, "repair A", [[0, 1], [1, 2]])
    weights.edit_weight("weight", "set", 0, "break B", [[0, 1], [2, 3]])
    assert not context.guard_current(tools, [])["accepted"]
    assert context.active_case_ids == list(TRAIN_IDS[:3])
    weights.edit_weight("weight", "set", 1, "repair B", [[0, 1], [2, 3]])
    weights.edit_weight("weight", "set", 0, "break X", [[0, 1], [0, 1]])
    assert not context.guard_current(tools, [])["accepted"]
    assert context.active_case_ids == list(TRAIN_IDS[:3])

    # Restart can discard scratch weights, but never forget observed constraints.
    resumed = RepairContext(host, frozen, weights, context.backend, routes, None)
    assert resumed.active_case_ids == list(TRAIN_IDS[:3])
    weights.edit_weight("weight", "set", 1, "compatible", [[0, 1], [0, 3]])
    accepted = resumed.guard_current(tools, [])
    assert accepted["accepted"]
    assert accepted["candidate_fingerprint"] == resumed.candidate_fingerprint()
    assert accepted["active_case_ids"] == list(TRAIN_IDS[:3])
    routes.close()


def test_guard_uses_official_route_and_restores_after_failure(api, host, tmp_path):
    context, weights, routes, _ = make_context(host, tmp_path)
    seen = []

    @contextmanager
    def official():
        seen.append("enter")
        try:
            yield
        finally:
            seen.append("exit")

    host.backend.official_session = official
    def broken(cases):
        assert seen[-1] == "enter"
        raise RuntimeError("injected official failure")
    host.backend.generate = broken
    weights.edit_weight("weight", "set", 1, "trial", [[0, 1], [0, 1]])
    before = weights.parameters["weight"].detach().clone()
    with pytest.raises(RuntimeError, match="official failure"):
        context.guard_current(GrowingTools(), [])
    assert seen == ["enter", "exit"]
    assert torch.equal(before, weights.parameters["weight"])
    assert context.certificate is None
    routes.close()


def test_guard_rejects_nontraining_scope_and_changed_transaction(api, host, tmp_path):
    from lrp_editing.evolution.repair import RepairContext
    context, weights, routes, frozen = make_context(host, tmp_path)
    with pytest.raises(ValueError, match="TRAIN|training"):
        RepairContext(host, {**frozen, "protected_case_ids": ["extra-0"]},
                      weights, context.backend, routes, None)
    with pytest.raises(ValueError, match="identity|changed"):
        RepairContext(host, {**frozen, "protected_case_ids": [TRAIN_IDS[1]]},
                      weights, context.backend, routes, None)
    routes.close()


def test_certificate_binds_complete_official_observations_and_rejects_tampering(api, host, tmp_path):
    context, weights, routes, _ = make_context(host, tmp_path)
    weights.edit_weight("weight", "set", 1, "pass target", [[0, 1], [0, 1]])
    result = context.guard_current(GrowingTools(), [])
    assert result["transaction_identity"] == context.identity
    assert context.validate_certificate(result)
    path = context.root / result["guard_receipt"]["filename"]
    path.write_text("{}")
    assert not context.validate_certificate(result)
    routes.close()


def test_exposure_failure_keeps_union_and_escapes_tool_validation_retry(api, host, tmp_path):
    context, weights, routes, _ = make_context(host, tmp_path, [TRAIN_IDS[1]])
    weights.edit_weight("weight", "set", 1, "pass target", [[0, 1], [0, 1]])
    tools = GrowingTools()
    def broken(*args):
        raise ValueError("bad parent anchor")
    tools.ensure_cases = broken
    with pytest.raises(RuntimeError, match="preparation"):
        context.guard_current(tools, [])
    assert context.active_case_ids == list(TRAIN_IDS[:2])
    assert json.loads(context.path.read_text())["active_case_ids"] == list(TRAIN_IDS[:2])
    routes.close()


def test_repair_settings_require_single_case_dev_gate_and_valid_write_budget(api, host):
    from lrp_editing.evolution.settings import validate_repair_settings
    good = replace(host.settings, batch_size=1, require_development_improvement=True,
                   require_training_protection=True, repair_max_weight_writes=5,
                   editing=replace(host.config, editor=replace(host.config.editor,
                                                               max_cases_per_pass=1)))
    validate_repair_settings(good)
    assert good.resolved()["require_training_protection"] is True
    assert good.resolved()["repair_max_weight_writes"] == 5
    for bad in (replace(good, batch_size=3),
                replace(good, require_development_improvement=False),
                replace(good, repair_max_weight_writes=0),
                replace(good, repair_max_weight_writes=True)):
        with pytest.raises(ValueError):
            validate_repair_settings(bad)
    assert "require_training_protection" not in host.settings.resolved()


def test_repair_prompt_has_joint_gate_and_no_contradictory_net_gain_rule(api, host):
    from lrp_editing.evolution.runtime import editing_system_prompt
    config = replace(host.config, editor=replace(host.config.editor,
                                                prompt_template="mechanism_v1",
                                                official_checker_only=True))
    prompt = editing_system_prompt(config, online=True,
                                   require_development_improvement=True,
                                   require_training_protection=True)
    assert "CUMULATIVE REGRESSION REPAIR" in prompt
    assert "same weight" in prompt
    assert "individual regressions are allowed" not in prompt
    assert "submits the best official-scoring state" not in prompt
    assert "at least two distinct nonzero strengths" not in prompt
    assert "never reset" in prompt
