import json

import pytest
import torch

from lrp_editing.config import WeightConfig
from lrp_editing.data import Dataset
from lrp_editing.weights import WeightStore


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "input.jsonl"
    rows = [
        {
            "key": key,
            "prompt": f"Case {key}: say PASS.",
            "instruction_id_list": ["synthetic:pass"],
            "kwargs": [{}],
        }
        for key in ("smoke-1", "passing", "holdout")
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return Dataset.load(path)


@pytest.fixture
def weights(tmp_path):
    model = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.arange(6).reshape(2, 3))
    return WeightStore(model, "tiny-test", tmp_path / "weights", WeightConfig())
