"""The historical failure allowance is cumulative and never applies to the target."""

import json
import sys
from contextlib import ExitStack
from dataclasses import replace

import pytest

from test_evolution import TRAIN_IDS, api, child_from_current, host  # noqa: F401
from test_repair_context import GrowingTools


def history_context(host, tmp_path, protected=TRAIN_IDS[1:3], **overrides):
    from lrp_editing.evolution.provider import CountedBackend
    from lrp_editing.evolution.repair import RepairContext
    from lrp_editing.evolution.space import EvolutionWeightStore

    parent = host.space.seed().candidate_id
    weights = EvolutionWeightStore(host.backend.model, host.backend.identity,
                                   tmp_path / "session", host.config.weights)
    frozen = dict(schema_version="autosaddler-training-protection/v1",
                  transaction_id="history:iteration:0:repair", iteration=0,
                  incumbent_candidate_id=parent, working_parent_candidate_id=parent,
                  target_case_ids=[TRAIN_IDS[0]], protected_case_ids=list(protected),
                  history_only_acceptance=True, training_protection_max_failures=1,
                  protect_skipped_cases=True)
    frozen.update(overrides)
    routes = ExitStack()
    context = RepairContext(host, frozen, weights,
                            CountedBackend(host.backend, float("inf")), routes, None)
    return context, weights, routes


def test_one_historical_failure_certifies_without_unneeded_attribution(api, host, tmp_path):
    context, weights, routes = history_context(host, tmp_path)
    try:
        weights.edit_weight("weight", "set", 1, "pass target", [[0, 1], [0, 1]])
        weights.edit_weight("weight", "set", 1, "keep history B", [[0, 1], [2, 3]])
        tools = GrowingTools()
        accepted = context.guard_current(tools, [])
        assert accepted["accepted"]
        assert accepted["failed_case_ids"] == [TRAIN_IDS[1]]
        assert context.active_case_ids == list(TRAIN_IDS[:2])
        assert not tools.additions  # A certified candidate exits; graphs cannot change its gate.
        assert context.validate_certificate(accepted)
        assert json.loads(context.path.read_text())["active_case_ids"] == list(TRAIN_IDS[:2])
    finally:
        routes.close()


def test_target_failure_cannot_consume_the_historical_allowance(api, host, tmp_path):
    context, weights, routes = history_context(host, tmp_path)
    try:
        weights.edit_weight("weight", "set", 1, "keep history", [[0, 1], [1, 3]])
        rejected = context.guard_current(GrowingTools(), [])
        assert not rejected["accepted"]
        assert rejected["failed_case_ids"] == [TRAIN_IDS[0]]
        assert context.certificate is None
    finally:
        routes.close()


def test_two_historical_failures_stay_in_union_across_retry_then_one_can_remain(api, host, tmp_path):
    from lrp_editing.evolution.repair import RepairContext

    context, weights, routes = history_context(host, tmp_path)
    try:
        weights.edit_weight("weight", "set", 1, "pass target", [[0, 1], [0, 1]])
        assert not context.guard_current(GrowingTools(), [])["accepted"]
        assert context.active_case_ids == list(TRAIN_IDS[:3])
        resumed = RepairContext(host, context.frozen, weights, context.backend, routes, None)
        assert resumed.active_case_ids == list(TRAIN_IDS[:3])
        weights.edit_weight("weight", "set", 1, "repair history A", [[0, 1], [1, 2]])
        accepted = resumed.guard_current(GrowingTools(), [])
        assert accepted["accepted"]
        assert accepted["failed_case_ids"] == [TRAIN_IDS[2]]
        assert resumed.active_case_ids == list(TRAIN_IDS[:3])
        assert resumed.validate_certificate(accepted)
        # A new trial can never reuse the successful receipt at another weight hash.
        weights.edit_weight("weight", "set", 0, "lose A again", [[0, 1], [1, 2]])
        assert not resumed.validate_certificate(accepted)
    finally:
        routes.close()


@pytest.mark.parametrize("new_failure", [TRAIN_IDS[0], TRAIN_IDS[2]])
def test_receipt_validation_recomputes_target_and_history_verdict(api, host, tmp_path, new_failure):
    from lrp_editing.evolution.online import digest
    from lrp_editing.io import file_hash

    context, weights, routes = history_context(host, tmp_path)
    try:
        weights.edit_weight("weight", "set", 1, "pass target", [[0, 1], [0, 1]])
        weights.edit_weight("weight", "set", 1, "keep B", [[0, 1], [2, 3]])
        certificate = context.guard_current(GrowingTools(), [])
        assert context.validate_certificate(certificate)
        path = context.root / certificate["guard_receipt"]["filename"]
        saved = json.loads(path.read_text())
        for row in saved["records"]:
            if row["case_id"] == new_failure:
                row["score"]["strict_prompt"] = False
        saved["observations_sha256"] = digest(saved["records"])
        path.write_text(json.dumps(saved))
        forged = {**certificate, "observations_sha256": saved["observations_sha256"],
                  "guard_receipt": {**certificate["guard_receipt"], "sha256": file_hash(path)}}
        # Even a self-consistent receipt checksum and accepted=True cannot admit
        # a failed target, or two historical failures.
        assert not context.validate_certificate(forged)
    finally:
        routes.close()


def test_revisited_historical_target_is_still_mandatory(api, host, tmp_path):
    context, weights, routes = history_context(host, tmp_path, TRAIN_IDS[:2])
    try:
        weights.edit_weight("weight", "set", 1, "keep other history", [[0, 1], [1, 2]])
        assert not context.guard_current(GrowingTools(), [])["accepted"]
        weights.edit_weight("weight", "set", 1, "repair target", [[0, 1], [0, 1]])
        assert context.guard_current(GrowingTools(), [])["accepted"]
    finally:
        routes.close()


@pytest.mark.parametrize("limit,mode", [(True, True), (-1, True), (1, False)])
def test_invalid_allowance_policy_is_rejected(api, host, tmp_path, limit, mode):
    with pytest.raises(ValueError, match="(histor|allow|protection|failures)"):
        history_context(host, tmp_path, training_protection_max_failures=limit,
                        history_only_acceptance=mode)


def tools_with_history(api, host, tmp_path, protected):
    from lrp_editing.data import Dataset
    from lrp_editing.evaluation import record
    from lrp_editing.evolution.provider import CountedBackend
    from lrp_editing.evolution.repair import RepairContext
    from lrp_editing.evolution.space import EvolutionWeightStore
    from lrp_editing.research import ResearchTools

    seed = host.space.seed()
    for case_id in protected:
        column = TRAIN_IDS.index(case_id)
        host.weights.edit_weight("weight", "set", 1, "historically passed",
                                 [[0, 1], [column, column + 1]])
    parent = child_from_current(api, host, seed, 0).candidate_id
    host.space.checkout(parent)
    weights = EvolutionWeightStore(host.backend.model, host.backend.identity,
                                   tmp_path / "session", host.config.weights)
    frozen = dict(schema_version="autosaddler-training-protection/v1",
                  transaction_id="history-real-tools", iteration=1,
                  incumbent_candidate_id=parent, working_parent_candidate_id=parent,
                  target_case_ids=[TRAIN_IDS[0]], protected_case_ids=list(protected),
                  history_only_acceptance=True, training_protection_max_failures=1,
                  protect_skipped_cases=True)
    routes = ExitStack()
    backend = CountedBackend(host.backend, float("inf"))
    context = RepairContext(host, frozen, weights, backend, routes, None)
    cases = host.dataset.select([TRAIN_IDS[0]])
    rows = [record(case, gen, host.evaluator.score(case, gen.response))
            for case, gen in zip(cases, backend.generate(cases), strict=True)]
    tools = ResearchTools(weights, backend, host.evaluator,
        Dataset(cases, host.dataset.source, host.dataset.fingerprint), [TRAIN_IDS[0]], rows,
        replace(host.config.editor, research_protocol=True, max_cases_per_pass=1,
                numeric_python=sys.executable), repair_context=context)
    return tools, context, weights, routes


def test_research_can_submit_new_tolerated_failure_from_authoritative_full_guard(api, host, tmp_path):
    tools, context, weights, routes = tools_with_history(api, host, tmp_path, TRAIN_IDS[1:2])
    try:
        weights.edit_weight("weight", "set", 1, "fix target", [[0, 1], [0, 1]])
        weights.edit_weight("weight", "set", 0, "lose history", [[0, 1], [1, 2]])
        result = tools.evaluate_cases([TRAIN_IDS[0]], "edited")
        assert result["repair_guard"]["accepted"] and tools.submitted
        assert context.active_case_ids == list(TRAIN_IDS[:2])
        assert tools.finalize("completed")["choice"] == "repair_certified"
        assert tools.weights.parameters["weight"][0, 0] == 1
    finally:
        tools.close()
        routes.close()


def test_research_active_precheck_allows_one_historical_failure_after_expansion(api, host, tmp_path):
    tools, context, weights, routes = tools_with_history(api, host, tmp_path, TRAIN_IDS[1:3])
    try:
        weights.edit_weight("weight", "set", 1, "fix target", [[0, 1], [0, 1]])
        weights.edit_weight("weight", "set", 0, "lose two history cases", [[0, 1], [1, 3]])
        first = tools.evaluate_cases([TRAIN_IDS[0]], "edited")
        assert not first["repair_guard"]["accepted"] and not tools.submitted
        assert context.active_case_ids == list(TRAIN_IDS[:3])
        assert tools.accessible_ids == set(TRAIN_IDS[:3])
        weights.edit_weight("weight", "set", 1, "recover history A", [[0, 1], [1, 2]])
        for case_id in TRAIN_IDS[:3]:
            result = tools.evaluate_cases([case_id], "edited")
        assert result["repair_guard"]["accepted"] and tools.submitted
        assert not result["candidate_verification"]["active_all_pass"]
        assert result["candidate_verification"]["active_within_allowance"]
        assert context.active_case_ids == list(TRAIN_IDS[:3])
        assert tools.finalize("completed")["choice"] == "repair_certified"
    finally:
        tools.close()
        routes.close()
