import json
from pathlib import Path

import pytest
import torch

from lrp_editing.config import WeightConfig
from lrp_editing.weights import WeightStore


def test_slice_edit_checkpoint_reset_and_restore(weights):
    base = weights.model.weight.detach().clone()
    weights.checkpoint("baseline")
    weights.edit_weight("weight", "add", 2, "test selected entries", [[0, 1], [1, 3]])
    assert torch.equal(weights.model.weight[0], torch.tensor([0.0, 3.0, 4.0]))
    assert weights.read_weight("weight", original=True)["values"] == base.tolist()
    saved = weights.model.weight.detach().clone()
    weights.checkpoint("improved")
    weights.restore("baseline")
    assert torch.equal(weights.model.weight, base)
    weights.restore("improved")
    assert torch.equal(weights.model.weight, saved)
    weights.reset()
    assert torch.equal(weights.model.weight, base)


@pytest.mark.parametrize("policy", ["unrestricted", "mit_exp8"])
def test_projection_and_rank_one_keep_other_columns(weights, policy):
    weights.limits = WeightConfig(edit_policy=policy)
    base = weights.model.weight.detach().clone()
    weights.project_out("weight", [1, 0], [1], 1, "remove first output direction")
    assert weights.model.weight[0, 1] == 0
    assert torch.equal(weights.model.weight[:, [0, 2]], base[:, [0, 2]])
    weights.rank_one_update("weight", [1, 2], [3], 0.5, "add direction", [[0, 2], [1, 2]])
    assert torch.equal(weights.model.weight[:, 1], torch.tensor([1.5, 7.0]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"operation": "set", "values": float("nan")},
        {"operation": "scale", "values": float("inf")},
        {"operation": "set", "values": [[1, 2, 3]]},
        {"operation": "set", "values": 0, "selection": [[-1, 1], [0, 1]]},
        {"operation": "set", "values": 0, "selection": [[0, 0], [0, 1]]},
        {"operation": "unknown", "values": 0},
    ],
)
def test_invalid_edits_are_atomic(weights, kwargs):
    before = weights.model.weight.detach().clone()
    with pytest.raises(ValueError):
        weights.edit_weight("weight", reason="invalid", **kwargs)
    assert torch.equal(weights.model.weight, before)
    assert not weights.originals
    assert weights.revision == 0


def test_low_precision_overflow_is_rejected(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False).half()
    weights = WeightStore(model, "half", tmp_path, WeightConfig())
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="non-finite"):
        weights.edit_weight("weight", "set", 1e10, "overflow")
    assert torch.equal(model.weight, before)


def test_original_context_restores_even_on_exception(weights):
    base = weights.model.weight.detach().clone()
    weights.edit_weight("weight", "add", 2, "test")
    edited = weights.model.weight.detach().clone()
    with pytest.raises(RuntimeError), weights.original_weights():
        assert torch.equal(weights.model.weight, base)
        raise RuntimeError("generation failed")
    assert torch.equal(weights.model.weight, edited)


def test_tied_parameters_remain_tied(tmp_path):
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(3, 2)
    model.head = torch.nn.Linear(2, 3, bias=False)
    model.head.weight = model.embedding.weight
    store = WeightStore(model, "tied", tmp_path, WeightConfig())
    store.edit_weight("head.weight", "set", 0, "tied edit", [[0, 1], [0, 2]])
    assert model.embedding.weight is model.head.weight
    assert store.changed_names() == ["embedding.weight"]
    store.checkpoint("edit")
    store.reset("head.weight")
    store.restore("edit")
    assert torch.count_nonzero(model.embedding.weight[0]) == 0


def test_checkpoint_rejects_different_base_and_corruption(weights, tmp_path):
    weights.edit_weight("weight", "add", 1, "edit")
    path = weights.checkpoint("test")["path"]
    other = WeightStore(
        torch.nn.Linear(3, 2, bias=False), "tiny-test", tmp_path / "other", WeightConfig()
    )
    with pytest.raises(ValueError, match="different base"):
        other.load_checkpoint(Path(path))
    target = weights.root / "checkpoints" / "test" / "weights.safetensors"
    target.write_bytes(b"corrupt")
    before = weights.model.weight.detach().clone()
    with pytest.raises(ValueError, match="checksum"):
        weights.restore("test")
    assert torch.equal(weights.model.weight, before)


def test_checkpoint_cannot_escape_and_is_not_overwritten(weights):
    with pytest.raises(ValueError):
        weights.checkpoint("../escape")
    weights.checkpoint("once")
    with pytest.raises(FileExistsError):
        weights.checkpoint("once")
    manifest = json.loads((weights.root / "checkpoints/once/manifest.json").read_text())
    assert manifest["edited_weights"] == []


def test_read_and_edit_limits(weights):
    weights.limits = WeightConfig(max_read_elements=2, max_edit_elements=2)
    with pytest.raises(ValueError, match="limit"):
        weights.read_weight("weight")
    with pytest.raises(ValueError, match="limit"):
        weights.edit_weight("weight", "set", 1, "too large")
    assert weights.read_weight("weight", [[0, 1], [0, 2]])["shape"] == [1, 2]


def test_large_finite_edits_have_finite_statistics(weights):
    import math

    result = weights.edit_weight("weight", "set", 1e38, "large finite update")
    assert math.isfinite(result["delta_l2"])
    assert math.isfinite(weights.inspect_weight("weight")["sample_mean"])


def test_journal_failure_rolls_back_the_edit(weights, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    original = weights.model.weight.detach().clone()
    monkeypatch.setattr("lrp_editing.weights.append_jsonl", fail)
    with pytest.raises(OSError, match="disk full"):
        weights.edit_weight("weight", "set", 1, "failed persistence")
    assert torch.equal(weights.model.weight, original)
    assert weights.revision == 0
    assert not weights.originals


@pytest.mark.parametrize(
    "name", ["model.norm.weight", "model.embed_tokens.weight", "lm_head.weight"]
)
def test_mit_protected_weights_and_tied_alias_are_readable_but_not_editable(tmp_path, name):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.norm = torch.nn.LayerNorm(2)
    model.model.embed_tokens = torch.nn.Embedding(3, 2)
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    store = WeightStore(model, "tied", tmp_path, WeightConfig(edit_policy="mit_exp8"))
    before = store.read_weight(name)
    with pytest.raises(ValueError, match="protects"):
        store.edit_weight(name, "add", 1, "attempt protected edit")
    assert store.read_weight(name) == before
    assert not store.originals and store.revision == 0


@pytest.mark.parametrize("operation", ["scale", "set"])
def test_mit_whole_tensor_scaling_is_rejected_atomically(weights, operation):
    weights.limits = WeightConfig(edit_policy="mit_exp8")
    base = weights.model.weight.detach().clone()
    values = 2 if operation == "scale" else (base * 2).tolist()
    with pytest.raises(ValueError, match="uniform scaling"):
        weights.edit_weight("weight", operation, values, "uniform scaling")
    assert torch.equal(weights.model.weight, base)
    assert not weights.originals and weights.revision == 0


def test_mit_chunked_scaling_cannot_complete_a_global_rescale(weights):
    weights.limits = WeightConfig(edit_policy="mit_exp8")
    weights.edit_weight("weight", "scale", 2, "first row only", [[0, 1], [0, 3]])
    partial = weights.model.weight.detach().clone()
    with pytest.raises(ValueError, match="uniform scaling"):
        weights.edit_weight("weight", "scale", 2, "complete scaling", [[1, 2], [0, 3]])
    assert torch.equal(weights.model.weight, partial)
    assert weights.revision == 1


def test_mit_checkpoint_import_cannot_bypass_edit_policy(weights):
    weights.limits = WeightConfig(edit_policy="unrestricted")
    base = weights.model.weight.detach().clone()
    weights.edit_weight("weight", "scale", 2, "legacy global edit")
    checkpoint = Path(weights.checkpoint("legacy")["path"])
    weights.reset()
    weights.limits = WeightConfig(edit_policy="mit_exp8")
    with pytest.raises(ValueError, match="uniform scaling"):
        weights.load_checkpoint(checkpoint)
    assert torch.equal(weights.model.weight, base)
