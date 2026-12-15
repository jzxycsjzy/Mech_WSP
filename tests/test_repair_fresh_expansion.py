"""Real host, weights, repair guard and attribution orchestration; graph work is synthetic."""

import json
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from test_evolution import api, host, child_from_current, TRAIN_IDS  # noqa: F401
from test_fresh_case_attribution import sha, write
from lrp_editing.attribution import Attribution
from lrp_editing.data import Dataset
from lrp_editing.evaluation import record


class GraphWorker:
    """Replace only graph generation/verification, preserving its on-disk contract."""

    config = {"fresh_edited_objectives": True}

    def __init__(self, host, root):
        self.host, self.root = host, root
        self.calls = []

    def event(self, *args, **kwargs):
        pass

    def verify_graph(self, directory, candidate):
        graph = json.loads((directory / "attribution_graph.json").read_text())
        assert graph["metadata"]["current_parent"]["candidate_id"] == candidate
        return graph

    def analyze(self, candidate, row, **kwargs):
        from lrp_editing.evolution.online import digest

        assert candidate == "sha256:" + digest(self.host.space.capture())
        return self.graph(candidate, row["case_id"], "fresh", row["generation"]["response"])

    def graph(self, candidate, case_id, kind, response):
        path = self.root / str(len(self.calls)) / "attribution_graph.json"
        write(path, {"metadata": {"current_parent": {"candidate_id": candidate},
                                  "kind": kind, "response": response}})
        self.calls.append((candidate, case_id, kind, response))
        return Attribution(case_id, "provided", graph={"measurement_id": str(len(self.calls))},
                           graph_file=str(path), graph_sha256=sha(path))


def test_fresh_repair_expansion_uses_w0_anchor_and_current_trial_graphs(api, host, tmp_path, monkeypatch):
    from lrp_editing.evolution.edited_attribution import EditedAttribution
    from lrp_editing.evolution.online import digest
    from lrp_editing.evolution.provider import CountedBackend
    from lrp_editing.evolution.repair import RepairContext
    from lrp_editing.evolution.space import EvolutionWeightStore
    from lrp_editing.research import ResearchTools

    target, protected = TRAIN_IDS[:2]
    seed = host.space.seed()
    host.weights.edit_weight("weight", "set", 1, "accepted protected pass", [[0, 1], [1, 2]])
    incumbent = child_from_current(api, host, seed, 0)
    parent = incumbent.candidate_id
    host.space.checkout(parent)
    weights = EvolutionWeightStore(host.backend.model, host.backend.identity,
                                   tmp_path / "editing", host.config.weights)
    worker = GraphWorker(host, tmp_path / "graph-worker")
    monkeypatch.setattr(host, "attributions", lambda candidate, rows:
                        [worker.analyze(candidate, row) for row in rows])
    cases = host.dataset.select([target])
    rows = [record(case, gen, host.evaluator.score(case, gen.response))
            for case, gen in zip(cases, host.backend.generate(cases), strict=True)]
    anchors = host.attributions(parent, rows)
    attribution = EditedAttribution(worker, weights, parent, anchors,
                                    measurement_namespace="integration-attempt")

    def matched(candidate, manifest, anchor):
        original = worker.verify_graph(Path(anchor.graph_file).parent, parent)
        assert candidate == "sha256:" + digest(host.space.capture())
        return worker.graph(candidate, anchor.case_id, "matched",
                            original["metadata"]["response"])

    monkeypatch.setattr(attribution, "_matched", matched)
    frozen = dict(schema_version="autosaddler-training-protection/v1",
                  transaction_id="fresh-integration", iteration=1,
                  incumbent_candidate_id=parent, incumbent_development_evaluation_id="dev-before",
                  working_parent_candidate_id=parent, target_case_ids=[target],
                  protected_case_ids=[protected])
    with ExitStack() as routes:
        counted = CountedBackend(host.backend, float("inf"))
        context = RepairContext(host, frozen, weights, counted, routes, None)
        tools = ResearchTools(weights, counted, host.evaluator,
            Dataset(cases, host.dataset.source, host.dataset.fingerprint), [target], rows,
            replace(host.config.editor, max_cases_per_pass=1, numeric_python=sys.executable),
            anchors, edited_attribution=attribution, repair_context=context)
        try:
            weights.edit_weight("weight", "set", 1, "fix target", [[0, 1], [0, 1]])
            weights.edit_weight("weight", "set", 0, "regress protected", [[0, 1], [1, 2]])
            trial = context.candidate_fingerprint()
            trial_tensor = weights.parameters["weight"].detach().clone()
            result = tools.evaluate_cases([target], "edited")
            assert not result["repair_guard"]["accepted"] and not tools.submitted
            assert context.active_case_ids == [target, protected]
            assert torch.equal(trial_tensor, weights.parameters["weight"])
            assert tools.baseline[protected]["generation"]["response"] == "PASS"
            anchor = attribution.anchors[protected]
            assert worker.verify_graph(Path(anchor.graph_file).parent, parent)["metadata"]["response"] == "PASS"
            current = json.loads(tools.read_attribution_file(protected)["content"])["metadata"]
            assert current["current_parent"]["candidate_id"] == trial
            assert current["kind"] == "fresh" and current["response"] == "FAIL"
            assert (trial, protected, "matched", "PASS") in worker.calls
            attribution.require_measured(host.space.capture())
            with pytest.raises(ValueError, match="accessible"):
                tools.get_case("extra-0")

            weights.edit_weight("weight", "set", 1, "compatible protected repair", [[0, 1], [1, 2]])
            tools.evaluate_cases([protected], "edited")
            assert not tools.submitted
            with pytest.raises(ValueError, match="every case"):
                attribution.require_measured(host.space.capture())
            tools.evaluate_cases([target], "edited")
            attribution.require_measured(host.space.capture())
            assert tools.finalize("completed")["choice"] == "repair_certified"
            assert set(tools.accessible_ids) == {target, protected}
            assert not any(case_id.startswith("extra") for _, case_id, _, _ in worker.calls)
        finally:
            tools.close()
