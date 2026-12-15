import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lrp_editing.config import EditorConfig, WeightConfig, load_config
from lrp_editing.evaluation import record
from lrp_editing.numeric import NumericWorkspace
from lrp_editing.quality import preservation_issues, quality_flags
from lrp_editing.research import ResearchTools
from lrp_editing.smoke import SyntheticBackend, SyntheticEvaluator
from lrp_editing.weights import WeightStore

ROOT = Path(__file__).resolve().parents[1]
CPU_PYTHON = os.environ.get("LRP_NUMERIC_PYTHON", str(ROOT / ".venv-cpu/bin/python"))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    if not Path(CPU_PYTHON).is_file():
        pytest.skip("Set LRP_NUMERIC_PYTHON to a CPU-only PyTorch interpreter")
    monkeypatch.setattr(
        "lrp_editing.numeric.shutil.disk_usage", lambda _: SimpleNamespace(free=16 << 30)
    )
    model = torch.nn.Linear(3, 2, bias=False)
    weights = WeightStore(model, "synthetic", tmp_path / "weights", WeightConfig())
    workspace = NumericWorkspace(weights, {}, tmp_path / "numeric", CPU_PYTHON)
    yield workspace
    workspace.close()


def test_persistent_numerical_execution_and_isolation(workspace, tmp_path):
    secret = tmp_path / "host-only.txt"
    secret.write_text("not visible in the numerical worker")
    result = workspace.execute(
        "import os\n"
        # Landlock blocks contents, but unlike mount namespaces it exposes metadata.
        f"try: open({str(secret)!r}).read()\n"
        "except OSError: pass\n"
        "else: raise AssertionError('Host file contents are readable')\n"
        "try: open('/dev/nvidia0','rb')\n"
        "except OSError: pass\n"
        "else: raise AssertionError('GPU device is accessible')\n"
        "assert torch.version.cuda is None and not torch.is_grad_enabled()\n"
        "try:\n    open('/tmp/not-allowed','w')\n"
        "except OSError:\n    pass\n"
        "else:\n    raise AssertionError('Writable filesystem')\n"
        "try:\n    os.fork()\n"
        "except PermissionError:\n    pass\n"
        "else:\n    raise AssertionError('Fork allowed')\n"
        "W0=load_original('weight')\n"
        "u=torch.tensor([1.,0.])\n"
        "save_note('mechanism', 'synthetic direction')\n"
        "save_array('direction',u)\n"
        "W0.shape"
    )
    assert result["ok"], result
    assert "torch.Size([2, 3])" in result["output"]
    result = workspace.execute(
        "assert read_note('mechanism')=='synthetic direction'\n"
        "assert np.array_equal(load_array('direction'),u.numpy())\n"
        "save_edit('weight', W0 - 0.1*torch.outer(u,u@W0), 'synthetic projection')\n"
        "edited()"
    )
    assert result["ok"], result
    expected = workspace.weights.originals["weight"].clone()
    expected[0] *= 0.9
    torch.testing.assert_close(workspace.weights.parameters["weight"], expected)
    assert secret.read_text() == "not visible in the numerical worker"


def test_failed_numerical_block_rolls_back_and_protected_weights_are_denied(workspace):
    before = workspace.weights.parameters["weight"].detach().clone()
    result = workspace.execute(
        "save_edit('weight',load('weight')+1,'temporary synthetic intervention')\n"
        "raise RuntimeError('deliberate failure')"
    )
    assert not result["ok"] and "deliberate failure" in result["error"]
    torch.testing.assert_close(workspace.weights.parameters["weight"], before)
    workspace.weights.protected_parameters.add("weight")
    result = workspace.execute("save_edit('weight',load('weight')+1,'forbidden')")
    assert not result["ok"] and "Protected" in result["error"]
    torch.testing.assert_close(workspace.weights.parameters["weight"], before)


def test_numeric_timeout_resets_worker_not_parent_weights(workspace):
    workspace.start()
    workspace.timeout = 0.2
    with pytest.raises(TimeoutError):
        workspace.execute("while True: pass")
    assert workspace.process is None
    workspace.timeout = 120
    assert workspace.execute("2+2")["output"].strip() == "4"


def test_numeric_disk_guard_refuses_export_without_mutating_weights(workspace, monkeypatch):
    monkeypatch.setattr("lrp_editing.numeric.shutil.disk_usage", lambda _: SimpleNamespace(free=1))
    result = workspace.execute("load('weight')")
    assert not result["ok"] and "Insufficient free disk" in result["error"]
    assert not workspace.weights.changed_names()


def test_extending_numeric_cases_preserves_worker_namespace_and_counters(workspace):
    assert workspace.execute("remember = 41")["ok"]
    process = workspace.process
    calls = workspace.calls
    rows = {"new-case": {"case_id": "new-case", "case_fingerprint": "frozen-parent"}}
    workspace.extend_cases(rows)
    assert workspace.process is process and workspace.calls == calls
    result = workspace.execute("assert CASES['new-case']['case_fingerprint'] == 'frozen-parent'\nremember + 1")
    assert result["ok"] and result["output"].strip() == "42"
    with pytest.raises(ValueError, match="conflict|changed"):
        workspace.extend_cases({"new-case": {"case_fingerprint": "other"}})


def research_tools(dataset, tmp_path):
    backend, evaluator = SyntheticBackend(), SyntheticEvaluator()
    cases = dataset.select(["smoke-1", "passing"])
    baseline = [
        record(case, generation, evaluator.score(case, generation.response))
        for case, generation in zip(cases, backend.generate(cases), strict=True)
    ]
    weights = WeightStore(backend.model, backend.identity, tmp_path / "edits", WeightConfig())
    return ResearchTools(
        weights,
        backend,
        evaluator,
        dataset,
        [case.case_id for case in cases],
        baseline,
        EditorConfig(research_protocol=True, numeric_python=CPU_PYTHON),
    )


def test_finalization_requires_all_cases_and_restores_verified_not_last_trial(dataset, tmp_path):
    tools = research_tools(dataset, tmp_path)
    try:
        tools.weights.edit_weight("weight", "set", 1, "repair")
        tools.evaluate_cases(["smoke-1"], "edited")
        with pytest.raises(ValueError, match="full-batch"):
            tools.submit_candidate("Done", [])
        result = tools.evaluate_cases(["smoke-1", "passing"], "edited")
        assert result["candidate_verification"]["eligible"]
        for value in (2, 3, 4):
            tools.weights.edit_weight("weight", "set", value, "another eligible trial")
            tools.evaluate_cases(["smoke-1", "passing"], "edited")
        assert len(list((tools.weights.root / "checkpoints").iterdir())) == 2
        tools.weights.edit_weight("weight", "set", -3, "unverified bad trial")
        with pytest.raises(ValueError, match="full-batch"):
            tools.submit_candidate("Done", [])
        choice = tools.finalize("max_rounds")
        assert choice["choice"] == "verified_fallback"
        assert tools.weights.parameters["weight"].item() == 1
    finally:
        tools.close()


def test_unverified_interruption_returns_parent_and_normal_exit_requires_submission(
    dataset, tmp_path
):
    tools = research_tools(dataset, tmp_path)
    try:
        tools.weights.edit_weight("weight", "set", 1, "unverified")
        assert tools.finalize("timeout")["choice"] == "parent_fallback"
        assert tools.weights.parameters["weight"].item() == 0
        with pytest.raises(ValueError, match="without submit_candidate"):
            tools.finalize("completed")
        tools.weights.edit_weight("weight", "set", 1, "verified")
        tools.evaluate_cases(["smoke-1", "passing"], "edited")
        result = tools.submit_candidate(
            "Verified synthetic repair",
            [
                {"case_id": key, "assessment": "PASS is the requested synthetic response."}
                for key in ("smoke-1", "passing")
            ],
        )
        assert result["submitted"]
        assert not tools.dispatch("reset_weights", {})["ok"]
    finally:
        tools.close()


def test_preservation_detects_hidden_subconstraint_and_degenerate_checker_pass(dataset, tmp_path):
    tools = research_tools(dataset, tmp_path)
    row = copy.deepcopy(tools.baseline["smoke-1"])
    row["score"]["strict_instructions"] = [True, False]
    child = copy.deepcopy(row)
    child["score"]["strict_instructions"] = [False, False]
    assert "lost strict instruction" in preservation_issues([row], [child])[0]
    child = copy.deepcopy(row)
    child["generation"]["response"] = "I'm a fire. I'm a storm. " * 100
    child["score"]["strict_prompt"] = True
    assert "severe_repetition" in quality_flags(child)
    assert any("degenerate" in issue for issue in preservation_issues([row], [child]))
    child["input"]["instruction_id_list"] = ["combination:two_responses"]
    child["generation"]["response"] = "A genuine response.******."
    assert "invalid_response_parts" in quality_flags(child)
    tools.close()


def test_research_config_preserves_virtual_environment_interpreter(tmp_path):
    path = tmp_path / "editing.json"
    path.write_text(json.dumps({"editor": {
        "numeric_python": CPU_PYTHON,
        "research_protocol": True,
        "prompt_template": "mechanism_v1",
    }}))
    config = load_config(path)
    assert config.editor.numeric_python == CPU_PYTHON
    from lrp_editing.prompts import system_prompt

    prompt = system_prompt(config.editor)
    assert "submit_candidate" in prompt and "load_probe" in prompt
    assert "{{" not in prompt
    assert "no shell, arbitrary Python" not in prompt
