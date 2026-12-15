import json
from dataclasses import replace
from pathlib import Path

import pytest

from lrp_editing.agent import OpenAIEditor
from lrp_editing.attribution import Attribution
from lrp_editing.config import Config, DataConfig, EditorConfig, WeightConfig
from lrp_editing.evaluation import Generation, record
from lrp_editing.io import file_hash
from lrp_editing.pipeline import Pipeline
from lrp_editing.smoke import (
    ScriptedClient,
    SyntheticBackend,
    SyntheticEvaluator,
    SyntheticPipeline,
    run_smoke,
)
from lrp_editing.tools import EditingTools
from lrp_editing.weights import WeightStore


def make_tools(dataset, tmp_path, backend=None, **limits):
    backend = backend or SyntheticBackend()
    evaluator = SyntheticEvaluator()
    cases = dataset.select(["smoke-1"])
    baseline = [
        record(case, gen, evaluator.score(case, gen.response))
        for case, gen in zip(cases, backend.generate(cases), strict=True)
    ]
    weights = WeightStore(backend.model, backend.identity, tmp_path / "tools", WeightConfig())
    return EditingTools(
        weights, backend, evaluator, dataset, ["smoke-1"], baseline, EditorConfig(**limits)
    )


def test_offline_smoke_persists_candidate_and_final(tmp_path):
    result = run_smoke(tmp_path)
    assert result["accepted"]
    assert result["editor"]["forward_passes"] == 2
    root = Path(result["run_dir"])
    assert (root / "checkpoints/final/weights.safetensors").is_file()
    assert json.loads((root / "manifest.json").read_text())["status"] == "completed"
    assert (root / "attributions.json").read_text().find('"skipped"') >= 0


def test_tools_disallow_private_cases_input_edits_and_budget_overruns(dataset, tmp_path):
    tools = make_tools(dataset, tmp_path, max_forward_passes=2, max_tool_calls=8)
    assert not tools.dispatch("get_case", {"case_id": "holdout"})["ok"]
    assert not tools.dispatch("edit_prompt", {"prompt": "PASS"})["ok"]
    assert not tools.dispatch("get_case", {"case_id": "smoke-1", "prompt": "PASS"})["ok"]
    assert not tools.dispatch("save_checkpoint", {"checkpoint_id": "final"})["ok"]
    result = tools.dispatch("evaluate_cases", {"case_ids": ["smoke-1"], "variant": "both"})
    assert result["ok"]
    assert tools.forward_passes == 2
    assert not tools.dispatch("inspect_activations", {"case_id": "smoke-1", "layers": [0]})["ok"]
    assert tools.forward_passes == 2
    assert tools.dispatch("read_weight", {"name": "weight"})["ok"]
    assert not tools.dispatch("unknown", {})["ok"]
    assert "exhausted" in tools.dispatch("list_weights", {})["error"]


def test_input_tampering_aborts_tools(dataset, tmp_path):
    tools = make_tools(dataset, tmp_path)
    dataset.source.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        tools.dispatch("edit_weight", {"name": "weight", "operation": "set", "values": 1})
    assert tools.backend.model.weight.item() == 0


def test_context_probes_are_opt_in_and_bound_to_baseline_and_budget(dataset, tmp_path):
    class ProbeBackend(SyntheticBackend):
        fail = False

        def probe_context(
            self, case, response, prefix_characters, modules, token_texts, prefix_key
        ):
            assert response == "FAIL"
            if self.fail:
                raise ValueError("probe failed")
            return {"case_id": case.case_id, "weight": self.model.weight.item()}

    disabled = make_tools(dataset, tmp_path / "disabled")
    assert "probe_context" not in {tool["function"]["name"] for tool in disabled.schemas}
    assert not disabled.dispatch("probe_context", {})["ok"]
    backend = ProbeBackend()
    tools = make_tools(
        dataset,
        tmp_path / "enabled",
        backend,
        context_probes=True,
        max_forward_passes=2,
    )
    assert "probe_context" in {tool["function"]["name"] for tool in tools.schemas}
    tools.weights.edit_weight("weight", "set", 1, "candidate")
    args = {"case_id": "smoke-1", "prefix_characters": 0, "modules": ["projection"]}
    assert not tools.dispatch("probe_context", {**args, "case_id": "holdout"})["ok"]
    assert not tools.dispatch("probe_context", {**args, "baseline_response": "PASS"})["ok"]
    assert not tools.dispatch("probe_context", {**args, "prefix_characters": 5})["ok"]
    assert tools.forward_passes == 0
    result = tools.dispatch("probe_context", args)
    assert result["ok"] and result["result"]["weight"] == 0
    assert backend.model.weight.item() == 1
    backend.fail = True
    assert not tools.dispatch("probe_context", args)["ok"]
    assert backend.model.weight.item() == 1
    assert tools.forward_passes == 2
    assert "exhausted" in tools.dispatch("probe_context", args)["error"]


class RegressionBackend(SyntheticBackend):
    def generate(self, cases):
        edited = self.model.weight.item() > 0
        return [
            Generation(
                c.case_id,
                "PASS" if (edited if c.case_id == "smoke-1" else not edited) else "FAIL",
                "raw",
                1,
                "eos",
            )
            for c in cases
        ]


def config_for(dataset, tmp_path, **data):
    return replace(
        Config(),
        editor=EditorConfig(prompt_template="legacy"),  # ScriptedClient uses the old scalar API.
        output_root=str(tmp_path / "runs"),
        data=DataConfig(path=str(dataset.source), **data),
    )


@pytest.mark.parametrize("use_symlink", [False, True])
def test_pipeline_refuses_outputs_inside_base_directory(dataset, tmp_path, use_symlink):
    base = tmp_path / "base"
    base.mkdir()
    output_parent = base
    if use_symlink:
        output_parent = tmp_path / "alias"
        output_parent.symlink_to(base, target_is_directory=True)
    config = config_for(dataset, tmp_path)
    config = replace(
        config,
        model=replace(config.model, name_or_path=str(base)),
        output_root=str(output_parent / "runs"),
    )
    with pytest.raises(ValueError, match="outside the base model directory"):
        Pipeline(config, SyntheticBackend(), SyntheticEvaluator()).run(edit=False)
    assert list(base.iterdir()) == []


def test_regression_rejects_candidate_but_preserves_it(dataset, tmp_path):
    config = config_for(dataset, tmp_path)
    backend = RegressionBackend()
    result = SyntheticPipeline(
        config, backend, SyntheticEvaluator(), OpenAIEditor(config.editor, ScriptedClient())
    ).run(case_ids=["smoke-1", "passing"])
    assert not result["accepted"]
    assert backend.model.weight.item() == 0
    assert result["candidate_comparison"]["regressed_case_ids"] == ["passing"]
    assert not result["edited_weights"]
    manifest = json.loads(
        (Path(result["run_dir"]) / "checkpoints/candidate/manifest.json").read_text()
    )
    assert manifest["edited_weights"] == ["weight"]


def test_holdout_is_hidden_and_does_not_select_weights(dataset, tmp_path):
    config = config_for(dataset, tmp_path, holdout_case_ids=("holdout",))
    result = SyntheticPipeline(
        config,
        RegressionBackend(),
        SyntheticEvaluator(),
        OpenAIEditor(config.editor, ScriptedClient()),
    ).run(case_ids=["smoke-1", "holdout"])
    assert result["accepted"]
    assert result["holdout_comparison"]["regressed_case_ids"] == ["holdout"]
    transcript = (Path(result["run_dir"]) / "agent.jsonl").read_text()
    assert "Case holdout: say PASS." not in transcript
    assert result["accessible_comparison"]["net_fixed"] == 1


def test_baseline_and_no_failure_never_call_editor(dataset, tmp_path):
    class ForbiddenEditor:
        def run(self, *args):
            pytest.fail("Editor should not run")

    config = config_for(dataset, tmp_path)
    pipeline = Pipeline(config, SyntheticBackend(), SyntheticEvaluator(), ForbiddenEditor())
    result = pipeline.run(edit=False, case_ids=["smoke-1"])
    assert result["editor"] is None
    with pytest.raises(ValueError, match="fresh"):
        pipeline.run()
    result = SyntheticPipeline(
        config, RegressionBackend(), SyntheticEvaluator(), ForbiddenEditor()
    ).run(case_ids=["passing"])
    assert result["acceptance_reason"] == "no_accessible_failures"


def test_error_rolls_back_model_and_persists_failure(dataset, tmp_path):
    class BrokenEditor:
        def run(self, content, tools, transcript):
            tools.dispatch(
                "edit_weight",
                {
                    "name": "weight",
                    "operation": "set",
                    "values": 1,
                    "reason": "temporary",
                },
            )
            raise RuntimeError("provider unavailable")

    config = config_for(dataset, tmp_path)
    backend = SyntheticBackend()
    with pytest.raises(RuntimeError, match="provider unavailable"):
        SyntheticPipeline(config, backend, SyntheticEvaluator(), BrokenEditor()).run(
            case_ids=["smoke-1"]
        )
    assert backend.model.weight.item() == 0
    manifests = list((tmp_path / "runs").glob("*/manifest.json"))
    assert json.loads(manifests[0].read_text())["status"] == "failed"


def test_checkpoint_can_be_evaluated_in_a_fresh_pipeline(dataset, tmp_path):
    config = config_for(dataset, tmp_path)
    result = SyntheticPipeline(
        config,
        SyntheticBackend(),
        SyntheticEvaluator(),
        OpenAIEditor(config.editor, ScriptedClient()),
    ).run(case_ids=["smoke-1"])
    rerun = Pipeline(config, SyntheticBackend(), SyntheticEvaluator()).run(
        edit=False,
        case_ids=["smoke-1"],
        checkpoint=Path(result["run_dir"]) / "checkpoints/final",
    )
    assert rerun["final"]["strict_prompt_accuracy"] == 1


def test_attribution_file_pages_are_complete_and_read_only(dataset, tmp_path):
    tools = make_tools(dataset, tmp_path)
    path = tmp_path / "graph.json"
    text = json.dumps(
        {"nodes": [{"label": "日本", "token": i} for i in range(50)]}, ensure_ascii=False
    )
    path.write_text(text)
    tools.attribution_files = {"smoke-1": (path, file_hash(path))}
    parts = []
    offset = 0
    while True:
        page = tools.read_attribution_file("smoke-1", offset=offset, limit=113)
        parts.append(page["content"])
        offset = page["next_offset"]
        if page["eof"]:
            break
    assert "".join(parts) == text
    with pytest.raises(ValueError, match="accessible"):
        tools.read_attribution_file("holdout")
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        tools.read_attribution_file("smoke-1")


def test_pipeline_archives_full_attribution_file(dataset, tmp_path):
    graph = tmp_path / "graph.json"
    graph.write_text('{"nodes":[],"edges":[]}')

    class Provider:
        def analyze(self, case, generation):
            return Attribution(case.case_id, "provided", graph_file=str(graph))

    config = config_for(dataset, tmp_path)
    result = SyntheticPipeline(
        config,
        SyntheticBackend(),
        SyntheticEvaluator(),
        OpenAIEditor(config.editor, ScriptedClient()),
        Provider(),
    ).run(case_ids=["smoke-1"])
    archived = list((Path(result["run_dir"]) / "attribution_files").glob("*.json"))
    assert len(archived) == 1
    assert archived[0].read_bytes() == graph.read_bytes()


@pytest.mark.parametrize("profile", ["legacy", "mit_exp8_ifeval", "mit_exp8_evidence"])
def test_real_pipeline_rejects_retired_editor_before_opening_run(dataset, tmp_path, profile):
    cfg = config_for(dataset, tmp_path)
    cfg = replace(cfg, editor=replace(cfg.editor, prompt_template=profile))
    with pytest.raises(ValueError, match="retired"):
        Pipeline(cfg).run()
    assert not Path(cfg.output_root).exists()
