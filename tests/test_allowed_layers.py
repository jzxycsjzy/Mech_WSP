"""CPU-only regression tests for the study's hard writable-layer boundary."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lrp_editing.config import WeightConfig, load_config
from lrp_editing.io import file_hash
from lrp_editing.weights import WeightStore


def tiny_model():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList(
        [torch.nn.Linear(2, 2, bias=False) for _ in range(3)]
    )
    model.model.norm = torch.nn.LayerNorm(2)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    return model


def store_at(tmp_path, allowed=(1,), *, policy="unrestricted", model=None):
    return WeightStore(
        tiny_model() if model is None else model,
        "tiny-layer-model",
        tmp_path,
        WeightConfig(edit_policy=policy, allowed_layers=allowed),
    )


def state(store):
    return {name: tensor.detach().clone() for name, tensor in store.parameters.items()}


def assert_unchanged(store, before, revision):
    assert store.revision == revision
    assert all(torch.equal(store.parameters[name], value) for name, value in before.items())


def test_config_roundtrip_normalizes_layers_and_preserves_legacy_none(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"weights": {"allowed_layers": [2, 1]}}))
    config = load_config(path)
    assert config.weights.allowed_layers == (1, 2)
    assert json.loads(json.dumps(config.to_dict()))["weights"]["allowed_layers"] == [1, 2]
    assert asdict(WeightConfig())["allowed_layers"] is None
    path.write_text("{}")
    assert load_config(path).weights.allowed_layers is None


@pytest.mark.parametrize("layers", ["1", 1, [True], [-1], [1.0], [1, 1], {1}])
def test_config_rejects_malformed_layer_policy(layers):
    with pytest.raises(ValueError, match="allowed_layers"):
        WeightConfig(allowed_layers=layers)


@pytest.mark.parametrize("operation", ["set", "add", "scale", "project", "rank_one", "noop"])
def test_all_edit_operations_reject_forbidden_layer_before_any_write(tmp_path, operation):
    store = store_at(tmp_path)
    name = "model.layers.0.weight"
    before = state(store)
    with pytest.raises(ValueError, match="allowed_layers"):
        if operation == "project":
            store.project_out(name, [1, 0], [0], 1, "forbidden projection")
        elif operation == "rank_one":
            store.rank_one_update(name, [1, 0], [1, 0], 1, "forbidden rank one")
        elif operation == "noop":
            store.edit_weight(name, "add", 0, "forbidden no-op")
        else:
            store.edit_weight(name, operation, 2, "forbidden direct edit")
    assert_unchanged(store, before, 0)
    assert not store.originals
    assert not (tmp_path / "edits.jsonl").exists()


def test_reads_keep_full_model_inventory_and_expose_writability(tmp_path):
    store = store_at(tmp_path)
    inventory = store.list_weights(limit=100)
    by_name = {item["name"]: item for item in inventory["weights"]}
    assert inventory["total"] == 5
    assert inventory["write_policy"]["allowed_layers"] == [1]
    assert inventory["write_policy"]["read_scope"] == "full_model"
    assert by_name["model.layers.1.weight"]["writable"]
    assert not by_name["model.layers.0.weight"]["writable"]
    assert not by_name["model.norm.weight"]["writable"]
    assert store.inspect_weight("model.layers.0.weight")["writable"] is False
    assert store.read_weight("model.layers.0.weight")["values"] == [[1, 2], [3, 4]]


def test_allowed_edit_reset_restore_and_original_context_work(tmp_path):
    store = store_at(tmp_path)
    name = "model.layers.1.weight"
    before = state(store)
    store.edit_weight(name, "add", 1, "allowed edit", [[0, 1], [0, 1]])
    assert store.read_weight(name)["values"] == [[2, 2], [3, 4]]
    store.checkpoint("allowed")
    with store.original_weights():
        assert store.read_weight(name)["values"] == [[1, 2], [3, 4]]
    assert store.read_weight(name)["values"] == [[2, 2], [3, 4]]
    store.reset()
    assert all(torch.equal(store.parameters[key], value) for key, value in before.items())
    store.restore("allowed")
    assert store.changed_names() == [name]
    assert store.read_weight(name)["values"] == [[2, 2], [3, 4]]


def test_none_preserves_legacy_writes_and_empty_tuple_denies_all(tmp_path):
    legacy = store_at(tmp_path / "legacy", allowed=None)
    legacy.edit_weight("model.norm.weight", "add", 1, "legacy nonlayer edit")
    assert legacy.read_weight("model.norm.weight")["values"] == [2, 2]
    locked = store_at(tmp_path / "locked", allowed=())
    with pytest.raises(ValueError, match="allowed_layers"):
        locked.edit_weight("model.layers.1.weight", "add", 1, "no writable layers")
    assert locked.read_weight("model.layers.1.weight")["shape"] == [2, 2]


def test_tied_allowed_alias_cannot_modify_a_forbidden_layer(tmp_path):
    model = tiny_model()
    model.model.layers[0].weight = model.model.layers[1].weight
    store = store_at(tmp_path, model=model)
    before = state(store)
    with pytest.raises(ValueError, match="allowed_layers"):
        store.edit_weight("model.layers.1.weight", "add", 1, "alias bypass")
    assert_unchanged(store, before, 0)
    assert not store.inspect_weight("model.layers.1.weight")["writable"]


@pytest.mark.parametrize("action", ["checkpoint", "reset", "original_context"])
def test_existing_forbidden_mutation_cannot_enter_copy_or_export_paths(tmp_path, action):
    store = store_at(tmp_path, allowed=None)
    store.edit_weight("model.layers.0.weight", "add", 1, "pre-policy mutation")
    store.edit_weight("model.layers.1.weight", "add", 1, "allowed mutation")
    store.limits = WeightConfig(edit_policy="unrestricted", allowed_layers=(1,))
    before, revision = state(store), store.revision
    with pytest.raises(ValueError, match="allowed_layers"):
        if action == "checkpoint":
            store.checkpoint("forbidden")
        elif action == "reset":
            store.reset()
        else:
            with store.original_weights():
                pytest.fail("must reject before yielding")
    assert_unchanged(store, before, revision)
    assert not (tmp_path / "checkpoints/forbidden").exists()


def test_forbidden_checkpoint_restore_is_atomic_with_existing_allowed_edit(tmp_path):
    source = store_at(tmp_path / "source", allowed=None)
    source.edit_weight("model.layers.0.weight", "add", 1, "legacy forbidden edit")
    path = Path(source.checkpoint("legacy")["path"])
    target = store_at(tmp_path / "target")
    target.edit_weight("model.layers.1.weight", "add", 1, "keep allowed edit")
    before, revision = state(target), target.revision
    with pytest.raises(ValueError, match="allowed_layers"):
        target.load_checkpoint(path)
    assert_unchanged(target, before, revision)
    assert target.changed_names() == ["model.layers.1.weight"]


def test_layer_policy_remains_independent_of_existing_mit_policy(tmp_path):
    store = store_at(tmp_path, policy="mit_exp8")
    with pytest.raises(ValueError, match="allowed_layers"):
        store.edit_weight("model.layers.0.weight", "add", 1, "forbidden block")
    with pytest.raises(ValueError, match="uniform scaling"):
        store.edit_weight("model.layers.1.weight", "scale", 2, "forbidden scaling")
    store.edit_weight("model.layers.1.weight", "add", 1, "valid selective edit", [[0, 1], [0, 1]])
    assert store.changed_names() == ["model.layers.1.weight"]


def make_space(store, tmp_path):
    import sys

    from lrp_editing.evolution.upstream import activate

    upstream = Path(__file__).resolve().parents[1] / "external/AutoSaddler"
    if sys.version_info < (3, 12) or not upstream.is_dir():
        pytest.skip("Optional local AutoSaddler integration")
    pytest.importorskip("jsonschema")
    pytest.importorskip("yaml")
    activate(upstream)
    from lrp_editing.evolution.space import WeightSpace

    return WeightSpace(store, SimpleNamespace(reload_weights=lambda revision: None), tmp_path)


def blob_reference(space, tensor):
    temporary = space.blob_root / "test.safetensors"
    save_file({"value": tensor.contiguous()}, temporary)
    digest = file_hash(temporary)
    temporary.rename(space.blob_root / f"{digest}.safetensors")
    return "sha256:" + digest


def inject_candidate(space, values):
    from autosaddler.v2.core.domain import canonical_json, sha256_digest

    candidate_id = sha256_digest(canonical_json(values))
    directory = space.store_root / candidate_id[7:]
    directory.mkdir(parents=True)
    (directory / "candidate.json").write_text(json.dumps(values))
    return candidate_id


@pytest.mark.parametrize("boundary", ["components", "checkout", "compose", "selection"])
def test_forged_candidate_is_rejected_before_copy_or_composition(tmp_path, boundary):
    store = store_at(tmp_path / "weights")
    space = make_space(store, tmp_path / "space")
    from autosaddler.v2.core.ports import CompositionPlan

    seed = space.seed()
    forged = dict(space.components(seed.candidate_id))
    forged["model.layers.0.weight"] = blob_reference(space, torch.zeros(2, 2))
    bad_id = inject_candidate(space, forged) if boundary != "compose" else None
    store.edit_weight("model.layers.1.weight", "add", 1, "retain current valid edit")
    before, revision = state(store), store.revision
    with pytest.raises(ValueError, match="allowed_layers"):
        if boundary == "components":
            space.components(bad_id)
        elif boundary == "checkout":
            space.checkout(bad_id)
        elif boundary == "compose":
            space.compose(CompositionPlan((seed.candidate_id,), {}, forged, "forged override"))
        else:
            space.validate_selection({"parent_ids": [bad_id], "component_sources": {}}, [bad_id])
    assert_unchanged(store, before, revision)


def test_allowed_candidate_checkout_and_baseline_reset(tmp_path):
    store = store_at(tmp_path / "weights")
    space = make_space(store, tmp_path / "space")
    from autosaddler.v2.core.ports import CompositionPlan

    seed = space.seed()
    name = "model.layers.1.weight"
    edited = torch.tensor([[2.0, 2.0], [3.0, 4.0]])
    reference = blob_reference(space, edited)
    child = space.compose(CompositionPlan((seed.candidate_id,), {}, {name: reference}, "allowed"))
    space.checkout(child.candidate_id)
    assert torch.equal(store.parameters[name], edited)
    assert space.capture() == space.components(child.candidate_id)
    space.checkout(seed.candidate_id)
    assert store.changed_names() == []
    assert store.read_weight(name)["values"] == [[1, 2], [3, 4]]


def test_numeric_backup_cannot_enqueue_a_forbidden_rollback(tmp_path):
    from lrp_editing.numeric import NumericWorkspace

    store = store_at(tmp_path / "weights")
    workspace = object.__new__(NumericWorkspace)
    workspace.weights, workspace.backups = store, {}
    with pytest.raises(ValueError, match="allowed_layers"):
        workspace._backup("model.layers.0.weight")
    assert workspace.backups == {}


def test_numeric_rollback_rejects_forbidden_copies_atomically(tmp_path):
    from lrp_editing.numeric import NumericWorkspace

    store = store_at(tmp_path / "weights")
    workspace = object.__new__(NumericWorkspace)
    workspace.weights = store
    workspace.backups = {"model.layers.0.weight": torch.zeros(2, 2)}
    before = state(store)
    with pytest.raises(ValueError, match="allowed_layers"):
        workspace._rollback()
    assert_unchanged(store, before, 0)


def test_checkout_revalidates_preloaded_components_before_reset(tmp_path, monkeypatch):
    store = store_at(tmp_path / "weights")
    space = make_space(store, tmp_path / "space")
    seed = space.seed()
    forged = dict(space.components(seed.candidate_id))
    forged["model.layers.0.weight"] = blob_reference(space, torch.zeros(2, 2))
    monkeypatch.setattr(space, "components", lambda _: forged)
    store.edit_weight("model.layers.1.weight", "add", 1, "retain current valid edit")
    before, revision = state(store), store.revision
    with pytest.raises(ValueError, match="allowed_layers"):
        space.checkout(seed.candidate_id)
    assert_unchanged(store, before, revision)
