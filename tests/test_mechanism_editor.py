import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lrp_editing.config import Config
from lrp_editing.evaluation import record
from lrp_editing.mechanism import MechanismTools
from lrp_editing.smoke import SyntheticBackend, SyntheticEvaluator
from lrp_editing.weights import WeightStore


def test_default_editor_measures_two_independent_doses(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lrp_editing.numeric.shutil.disk_usage", lambda _: SimpleNamespace(free=16 << 30)
    )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(3, 2, bias=False)
            self.model.layers = torch.nn.ModuleList([layer])

        @property
        def weight(self):
            return self.model.layers[0].mlp.down_proj.weight[0, 0]

    backend, judge, cfg = SyntheticBackend(), SyntheticEvaluator(), Config()
    executable = os.environ.get("LRP_NUMERIC_PYTHON", cfg.editor.numeric_python)
    if not Path(executable).is_file():
        pytest.skip("Set LRP_NUMERIC_PYTHON to a CPU-only PyTorch interpreter")
    cfg = replace(cfg, editor=replace(cfg.editor, numeric_python=executable))
    backend.model = Model()
    name = "model.layers.0.mlp.down_proj.weight"
    w = backend.model.get_parameter(name)
    with torch.no_grad():
        w.copy_(torch.tensor([[-1.0, 2.0, 3.0], [1.0, 4.0, 5.0]]))
    orig = w.detach().clone()
    cases = dataset.select(["smoke-1"])
    baseline = [
        record(c, g, judge.score(c, g.response))
        for c, g in zip(cases, backend.generate(cases), strict=True)
    ]
    store = WeightStore(backend.model, "paired-test", tmp_path / "weights", cfg.weights)
    tools = MechanismTools(store, backend, judge, dataset, ["smoke-1"], baseline, cfg.editor)

    def call(tool, **kw):
        result = tools.dispatch(tool, kw)
        assert result["ok"], result
        return result["result"]

    try:
        ref = call("get_case", case_id="smoke-1")["mechanism_evidence_ref"]
        plan = dict(
            patch_id="first",
            name=name,
            columns=[0],
            delta_array="candidate",
            doses=[1.0, 2.0],
            hypothesis="The first column controls the synthetic decision",
            alternative="All columns might matter",
            prediction="The decision flips",
            falsifier="The output stays unchanged",
            preservation="Other columns",
            evidence_refs=[ref],
        )
        delta = np.array([[2.0], [-0.5]], dtype=np.float32)
        computed = call(
            "python",
            code=f"W=load_original({name!r})\n"
            "save_array('candidate', np.array([[-2*W[0,0].item()],[-0.5*W[1,0].item()]], "
            "dtype=np.float32))",
        )
        assert computed["ok"], computed
        denied = call("python", code=f"save_edit({name!r}, W + 1, 'bypass')")
        assert not denied["ok"] and "write_dose" in denied["error"]
        assert torch.equal(w, orig)
        assert not tools.dispatch("declare_patch", {**plan, "evidence_refs": ["unknown"]})["ok"]
        assert not tools.dispatch("declare_patch", {**plan, "doses": [-1, 1]})["ok"]
        call("declare_patch", **plan)
        for dose in (1.0, 2.0):
            assert not tools.dispatch("write_dose", {"patch_id": "first", "dose": 3})["ok"]
            call("write_dose", patch_id="first", dose=dose)
            expected = orig.clone()
            expected[:, 0] += torch.from_numpy(delta[:, 0]) * dose
            assert torch.equal(w, expected)
            if dose == 1:
                assert not tools.dispatch("write_dose", {"patch_id": "first", "dose": 2})["ok"]
                assert not tools.dispatch(
                    "evaluate_cases", {"case_ids": ["smoke-1"], "variant": "edited"}
                )["ok"]
            result = call("evaluate_cases", case_ids=["smoke-1"], variant="both")
            assert result["original"]["records"][0]["generation"]["response"] == "FAIL"
            assert result["edited"]["records"][0]["generation"]["response"] == "PASS"
            reviews = [{"case_id": "smoke-1", "assessment": "PASS with EOS"}]
            submission = tools.dispatch(
                "submit_candidate", {"reason": "measured", "reviews": reviews}
            )
            if dose == 1:
                assert not submission["ok"] and "two distinct strengths" in submission["error"]
                assert tools.finalize("timeout")["choice"] == "parent_fallback"
                assert torch.equal(w, orig)
            else:
                assert submission["ok"], submission
                assert tools.finalize("completed")["choice"] == "explicit"
        writes = [
            json.loads(v) for v in (store.root / "formulas/writes.jsonl").read_text().splitlines()
        ]
        assert [x["parent"] for x in writes] == ["parent", "parent"]
        assert writes[0]["delta_sha256"] == writes[1]["delta_sha256"]
        assert writes[0]["after"] != writes[1]["after"]
        assert not {"edit_weight", "rank_one_update", "project_out"} & tools.functions.keys()
    finally:
        tools.close()
