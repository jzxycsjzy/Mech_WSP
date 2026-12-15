from dataclasses import replace

import pytest
import torch

from test_backends_attribution import tiny_qwen  # noqa: F401
from lrp_editing.config import GenerationConfig
from lrp_editing.weights import WeightStore
from lrp_editing.config import WeightConfig


class FakeClient:
    def __init__(self):
        self.batches = []
        self.updates = []
        self.fail_sync = False
        self.closed = False

    def sync_weights(self, tensors):
        if self.fail_sync:
            raise RuntimeError("sync rejected")
        self.updates.append({k: v.clone() for k, v in tensors.items()})
        return {"updated": list(tensors)}

    def generate(self, prompt_token_ids, max_new_tokens, eos_token_ids):
        self.batches.append(prompt_token_ids)
        return [{"token_ids": [3, 2], "finish_reason": "eos"} for _ in prompt_token_ids]

    def close(self):
        self.closed = True


def hybrid(tiny_qwen, tmp_path, client):
    from lrp_editing.hybrid_backend import HybridBackend
    config = replace(tiny_qwen, backend="vllm", vllm_python="test-python",
                     vllm_work_dir=str(tmp_path / "inference"), vllm_max_model_len=128)
    return HybridBackend(config, GenerationConfig(max_new_tokens=8), client=client)


def test_prefetch_batches_and_preserves_sampled_eos(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    cases = dataset.cases[:2]
    backend.prefetch(cases)
    result = [backend.generate((case,))[0] for case in cases]
    assert len(client.batches) == 1
    assert len(client.batches[0]) == len(cases)
    assert [g.case_id for g in result] == [c.case_id for c in cases]
    assert all(g.token_ids == (3, 2) and g.finish_reason == "eos" for g in result)
    assert all(g.response == "PASS" for g in result)
    assert client.updates == []


def test_sync_original_context_and_rollback_at_same_revision(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    cases = dataset.cases[:1]
    weights = WeightStore(backend.model, backend.identity, tmp_path / "weights",
                          WeightConfig(edit_policy="unrestricted"))
    original = backend.model.lm_head.weight.detach().clone()
    weights.edit_weight("lm_head.weight", "add", [[1.0] * 16], "test", [[3, 4], [0, 16]])
    revision = weights.revision
    backend.reload_weights(revision)
    backend.generate(cases)
    edited = backend.model.lm_head.weight.detach().clone()
    with weights.original_weights():
        assert weights.revision == revision
        backend.reload_weights(revision)
        backend.generate(cases)
    assert weights.revision == revision
    backend.reload_weights(revision)
    backend.generate(cases)
    assert len(client.updates) == 3
    for update, expected in zip(client.updates, [edited, original, edited], strict=True):
        assert torch.equal(update["lm_head.weight"], expected)
    assert len(client.batches) == 3


def test_failed_sync_never_generates_or_marks_version_synced(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    with torch.no_grad():
        backend.model.lm_head.weight.add_(1)
    client.fail_sync = True
    with pytest.raises(RuntimeError, match="sync rejected"):
        backend.generate(dataset.cases[:1])
    assert client.batches == []
    client.fail_sync = False
    backend.generate(dataset.cases[:1])
    assert len(client.updates) == 1


def test_weight_change_without_reload_invalidates_prefetch(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    backend.prefetch(dataset.cases[:1])
    with torch.no_grad():
        backend.model.lm_head.weight.add_(1)
    backend.generate(dataset.cases[:1])
    assert len(client.batches) == 2
    assert len(client.updates) == 1


def test_prefix_generation_uses_exact_ids(tiny_qwen, tmp_path):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    assert backend.generate_prefixes([[4, 5], [4, 6]], max_new_tokens=2) == [[3, 2], [3, 2]]
    assert client.batches == [[[4, 5], [4, 6]]]
    backend.close()
    assert client.closed


def test_inference_rejects_weights_changed_during_generation(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    generate = client.generate

    def mutate(*args, **kwargs):
        result = generate(*args, **kwargs)
        with torch.no_grad():
            backend.model.lm_head.weight.add_(1)
        return result

    client.generate = mutate
    with pytest.raises(RuntimeError, match="during vLLM generation"):
        backend.generate(dataset.cases[:1])


def test_official_session_overrides_nested_tf_route_without_changing_weights(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    with backend.transformers_session(), backend.transformers_session():
        with torch.no_grad():
            backend.model.lm_head.weight.add_(1)
        state = backend._snapshot()
        with backend.official_session():
            with backend.official_session():
                assert backend.generate(dataset.cases[:1])[0].provenance["backend"] == "vllm"
            assert backend._transformers_depth == 0
        assert backend._transformers_depth == 2
        assert backend._snapshot() == state
        assert len(client.updates) == 1
    assert backend._transformers_depth == 0


def test_official_session_restores_edit_route_after_sync_failure(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    with backend.transformers_session():
        with torch.no_grad():
            backend.model.lm_head.weight.add_(1)
        client.fail_sync = True
        with pytest.raises(RuntimeError, match="sync rejected"):
            with backend.official_session():
                backend.generate(dataset.cases[:1])
        assert backend._transformers_depth == 1 and not backend._cached
        client.fail_sync = False
        with backend.official_session():
            backend.generate(dataset.cases[:1])
        assert len(client.updates) == 1
