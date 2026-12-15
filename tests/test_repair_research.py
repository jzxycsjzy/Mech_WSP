"""One repair session certifies one exact weight state over its current constraints."""

import copy
import json
from dataclasses import replace

import pytest
import torch

from lrp_editing.config import EditorConfig, WeightConfig
from lrp_editing.attribution import Attribution
from lrp_editing.data import Dataset
from lrp_editing.evaluation import record
from lrp_editing.research import ResearchTools
from lrp_editing.smoke import SyntheticBackend, SyntheticEvaluator
from lrp_editing.weights import WeightStore


class RepairContext:
    def __init__(self, weights, ids):
        self.weights = weights
        self.active_case_ids = list(ids)
        self.calls = []
        self.guard = None

    def candidate_fingerprint(self):
        return str(self.weights.parameters["weight"].item())

    def guard_current(self, tools, records):
        self.calls.append(copy.deepcopy(records))
        if self.guard:
            return self.guard(tools, records)
        return {"accepted": True, "active_case_ids": self.active_case_ids,
                "candidate_fingerprint": self.candidate_fingerprint()}


def repair_tools(dataset, tmp_path, ids=("smoke-1", "passing")):
    backend, evaluator = SyntheticBackend(), SyntheticEvaluator()
    cases = dataset.select(ids)
    baseline = [record(case, gen, evaluator.score(case, gen.response))
                for case, gen in zip(cases, backend.generate(cases), strict=True)]
    weights = WeightStore(backend.model, backend.identity, tmp_path / "edits", WeightConfig())
    context = RepairContext(weights, ids)
    tools = ResearchTools(weights, backend, evaluator,
                          Dataset(cases, dataset.source, dataset.fingerprint), ids, baseline,
                          EditorConfig(research_protocol=True, max_cases_per_pass=1),
                          repair_context=context)
    return tools, context


def test_repair_aggregates_single_case_passes_at_one_hash_and_auto_submits(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path)
    try:
        tools.weights.edit_weight("weight", "set", 1, "repair")
        tools.evaluate_cases(["smoke-1"], "edited")
        assert not context.calls and not tools.submitted
        result = tools.evaluate_cases(["passing"], "edited")
        assert len(context.calls) == 1
        assert {row["case_id"] for row in context.calls[0]} == set(context.active_case_ids)
        assert result["repair_guard"]["accepted"] and tools.submitted
        assert not tools.dispatch("reset_weights", {})["ok"]
        assert tools.finalize("completed")["choice"] == "repair_certified"
        assert tools.weights.parameters["weight"].item() == 1
    finally:
        tools.close()


def test_repair_never_combines_passes_at_different_weight_hashes(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path)
    try:
        tools.weights.edit_weight("weight", "set", 1, "first trial")
        tools.evaluate_cases(["smoke-1"], "edited")
        tools.weights.edit_weight("weight", "set", 2, "second trial")
        tools.evaluate_cases(["passing"], "edited")
        assert not context.calls and not tools.submitted
        tools.evaluate_cases(["smoke-1"], "edited")
        assert len(context.calls) == 1 and tools.submitted
    finally:
        tools.close()


def test_repair_guard_failure_has_no_best_fallback_after_expansion(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        parent_case = dataset.select(["passing"])[0]
        parent_row = record(parent_case, tools.backend.generate([parent_case])[0],
                            tools.evaluator.score(parent_case, "FAIL"))

        def expand(current, rows):
            context.active_case_ids.append("passing")
            current.ensure_cases([parent_case], [parent_row], [])
            return {"accepted": False, "active_case_ids": context.active_case_ids}

        context.guard = expand
        tools.weights.edit_weight("weight", "set", 1, "partial repair")
        tools.evaluate_cases(["smoke-1"], "edited")
        assert not tools.submitted and tools.best is None and tools.verified is None
        assert tools.accessible_ids == {"smoke-1", "passing"}
        assert tools.get_case("passing")["generation"]["response"] == "FAIL"
        assert tools.workspace.calls == 0
        catalog = json.loads((tools.workspace.inputs / "catalog.json").read_text())
        assert set(catalog["cases"]) == tools.accessible_ids
        assert tools.finalize("max_rounds")["choice"] == "parent_fallback"
        assert tools.weights.parameters["weight"].item() == 0
    finally:
        tools.close()


@pytest.mark.parametrize("change", ["weight", "scope"])
def test_repair_certificate_cannot_finalize_another_hash_or_scope(dataset, tmp_path, change):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        tools.weights.edit_weight("weight", "set", 1, "repair")
        tools.evaluate_cases(["smoke-1"], "edited")
        if change == "weight":
            # A content change without changing the public revision still invalidates it.
            with torch.no_grad():
                tools.weights.parameters["weight"].fill_(2)
        else:
            context.active_case_ids.append("passing")
        assert tools.finalize("completed")["choice"] == "parent_fallback"
        assert tools.weights.parameters["weight"].item() == 0
    finally:
        tools.close()


@pytest.mark.parametrize("rejection", [False, ValueError("corrupt receipt"), OSError("missing receipt")])
def test_repair_finalize_revalidates_host_certificate_receipt(dataset, tmp_path, rejection):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        tools.weights.edit_weight("weight", "set", 1, "repair")
        tools.evaluate_cases(["smoke-1"], "edited")

        def validate(certificate):
            assert certificate["accepted"] and certificate["candidate_fingerprint"] == "1.0"
            if isinstance(rejection, BaseException):
                raise rejection
            return rejection

        context.validate_certificate = validate
        assert tools.finalize("completed")["choice"] == "parent_fallback"
        assert tools.weights.parameters["weight"].item() == 0
    finally:
        tools.close()


def test_repair_guard_error_cannot_leave_previously_eligible_weights(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        def fail(current, rows):
            context.active_case_ids.append("passing")
            raise RuntimeError("anchor preparation interrupted")

        context.guard = fail
        tools.weights.edit_weight("weight", "set", 1, "repair")
        with pytest.raises(RuntimeError, match="interrupted"):
            tools.evaluate_cases(["smoke-1"], "edited")
        assert tools.best is None and tools.verified is None and not tools.submitted
        assert tools.finalize("timeout")["choice"] == "parent_fallback"
    finally:
        tools.close()


def test_repair_submit_cannot_bypass_guard(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path)
    try:
        tools.limits = replace(tools.limits, official_checker_only=True)
        tools.weights.edit_weight("weight", "set", 1, "unverified")
        with pytest.raises(ValueError, match="certif"):
            tools.submit_candidate("finish early", [])
        assert not context.calls and not tools.submitted
    finally:
        tools.close()


def test_ensure_cases_rejects_unexposed_or_changed_parent_evidence(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        case = dataset.select(["passing"])[0]
        row = record(case, tools.backend.generate([case])[0], tools.evaluator.score(case, "FAIL"))
        with pytest.raises(ValueError, match="authorized|active|exposed"):
            tools.ensure_cases([case], [row], [])
        context.active_case_ids.append(case.case_id)
        invalid = {**row, "case_fingerprint": "wrong"}
        with pytest.raises(ValueError, match="fingerprint"):
            tools.ensure_cases([case], [invalid], [])
        assert tools.accessible_ids == {"smoke-1"}
    finally:
        tools.close()


class Budget:
    def __init__(self):
        self.used = {"tool": 0, "forward": 3}
        self.caps = {"tool": 2, "forward": 4}

    def charge(self, kind, amount=1):
        if self.remaining(kind) < amount:
            raise RuntimeError("durable budget exhausted")
        self.used[kind] += amount

    def remaining(self, kind):
        return self.caps[kind] - self.used[kind]


def test_shared_budget_includes_guard_forwards_and_failed_generation(dataset, tmp_path):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    budget = Budget()
    tools.repair_budget = budget
    try:
        assert tools.budget_status()["remaining_forward_passes"] == 1

        def fail(cases):
            raise RuntimeError("generation interrupted")

        tools.backend.generate = fail
        with pytest.raises(RuntimeError, match="generation interrupted"):
            tools.dispatch("evaluate_cases", {"case_ids": ["smoke-1"], "variant": "edited"})
        assert budget.used == {"tool": 1, "forward": 4}
        with pytest.raises(RuntimeError, match="durable budget"):
            tools.dispatch("evaluate_cases", {"case_ids": ["smoke-1"], "variant": "edited"})
        assert budget.used == {"tool": 2, "forward": 4}
    finally:
        tools.close()


def test_numeric_extension_updates_catalog_without_starting_or_charging_worker(dataset, tmp_path):
    tools, _ = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        row = {"case_id": "new-case", "case_fingerprint": "frozen-parent"}
        tools.workspace.extend_cases({"new-case": row})
        catalog = json.loads((tools.workspace.inputs / "catalog.json").read_text())
        assert catalog["cases"]["new-case"] == row
        assert tools.workspace.process is None and tools.workspace.calls == 0
        with pytest.raises(ValueError, match="conflict|changed"):
            tools.workspace.extend_cases({"new-case": {"case_fingerprint": "wrong"}})
    finally:
        tools.close()


@pytest.mark.parametrize("status", ["skipped", "unavailable", "unavailable_for_parent",
                                   "missing", "mismatched"])
def test_repair_without_lrp_accepts_explicit_absent_attributions(dataset, tmp_path, status):
    tools, context = repair_tools(dataset, tmp_path, ("smoke-1",))
    try:
        case = dataset.select(["passing"])[0]
        row = record(case, tools.backend.generate([case])[0], tools.evaluator.score(case, "FAIL"))
        context.active_case_ids.append(case.case_id)
        tools.ensure_cases([case], [row], [Attribution(case.case_id, status)])
        assert tools.get_case(case.case_id) == row
        assert case.case_id not in tools.attribution_files
    finally:
        tools.close()
