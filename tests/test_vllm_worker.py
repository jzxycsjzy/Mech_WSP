import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lrp_editing.vllm_worker import apply_weight_file, normalize_outputs, parameter_view


def packed_model():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = torch.nn.Linear(4, 8, bias=False)
    layer.self_attn.q_size = 4
    layer.self_attn.kv_size = 2
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = torch.nn.Linear(4, 6, bias=False)
    layer.mlp.down_proj = torch.nn.Linear(3, 4, bias=False)
    model.model.layers = torch.nn.ModuleList([layer])
    return model


def test_packed_views_preserve_each_hf_projection():
    model = packed_model()
    with torch.no_grad():
        model.model.layers[0].self_attn.qkv_proj.weight.copy_(torch.arange(32).view(8, 4))
        model.model.layers[0].mlp.gate_up_proj.weight.copy_(torch.arange(24).view(6, 4))
    name, value = parameter_view(model, "model.layers.0.self_attn.k_proj.weight")
    assert name == "model.layers.0.self_attn.qkv_proj.weight"
    assert value.tolist() == [[16, 17, 18, 19], [20, 21, 22, 23]]
    _, value = parameter_view(model, "model.layers.0.mlp.up_proj.weight")
    assert value.tolist() == [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]


def test_top_level_lm_head_can_be_synchronized():
    model = packed_model()
    model.lm_head = torch.nn.Linear(4, 10, bias=False)
    name, value = parameter_view(model, "lm_head.weight")
    assert name == "lm_head.weight"
    assert value is model.lm_head.weight


def test_sync_requires_exact_post_load_values_and_acknowledges_checksum(tmp_path):
    model = packed_model()
    key = "model.layers.0.mlp.down_proj.weight"
    value = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    path = tmp_path / "weights.safetensors"
    save_file({key: value}, str(path))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()

    def load_weights(items):
        for name, tensor in items:
            model.get_parameter(name).data.copy_(tensor)
        return {key}

    model.load_weights = load_weights
    engine = SimpleNamespace(apply_model=lambda fn: [fn(model)], reset_prefix_cache=lambda: None)
    result = apply_weight_file(engine, path, checksum, tmp_path)
    assert result["sha256"] == checksum
    assert result["verified_tensors"] == 1
    assert torch.equal(model.get_parameter(key), value)

    # A worker that says it loaded a tensor but leaves stale weights must fail.
    model.get_parameter(key).data.zero_()
    model.load_weights = lambda items: {key}
    with pytest.raises(RuntimeError, match="verification"):
        apply_weight_file(engine, path, checksum, tmp_path)


def test_sync_rejects_bad_checksum_before_loading(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"x": torch.ones(1)}, str(path))
    engine = SimpleNamespace(apply_model=lambda fn: pytest.fail("must not touch model"))
    with pytest.raises(ValueError, match="checksum"):
        apply_weight_file(engine, path, "0" * 64, tmp_path)


def output(prompt, ids, reason="stop", stop_reason=None):
    return SimpleNamespace(
        finished=True,
        prompt_token_ids=prompt,
        outputs=[SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop_reason)],
    )


def test_generated_eos_is_kept_and_length_output_is_unchanged():
    outputs = [output([1], [4, 9], stop_reason=9), output([2], [5, 6], "length")]
    assert normalize_outputs(outputs, [[1], [2]], [9], 2) == [
        {"token_ids": [4, 9], "finish_reason": "eos"},
        {"token_ids": [5, 6], "finish_reason": "length"},
    ]


def test_missing_eos_is_rejected_instead_of_fabricated():
    with pytest.raises(RuntimeError, match="EOS"):
        normalize_outputs([output([1], [4], stop_reason=9)], [[1]], [9], 2)


def test_reordered_or_truncated_generations_are_rejected():
    with pytest.raises(RuntimeError, match="prompt"):
        normalize_outputs([output([2], [4, 9])], [[1]], [9], 2)
    with pytest.raises(RuntimeError, match="length"):
        normalize_outputs([output([1], [4], "length")], [[1]], [9], 2)
