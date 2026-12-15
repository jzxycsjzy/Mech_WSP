"""Real GPU generation, verified weight synchronization and rollback smoke."""
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

import detached as d


def main():
    d.assert_context()
    from lrp_editing.backends import build_backend
    from lrp_editing.config import load_config
    from lrp_editing.data import Dataset
    config = load_config(d.HERE / 'editing.json')
    cases = Dataset.load(config.data.path).select(config.data.edit_case_ids[:3])
    generation = replace(config.generation, max_new_tokens=32)
    started = time.monotonic()
    print('initializing hybrid backend', flush=True)
    backend = build_backend(config.model, generation)
    startup = time.monotonic() - started
    acknowledgements = []
    sync = backend._client.sync_weights

    def recorded_sync(tensors):
        receipt = sync(tensors)
        acknowledgements.append({'names': sorted(tensors), 'receipt': receipt})
        return receipt

    backend._client.sync_weights = recorded_sync
    try:
        begin = time.monotonic()
        baseline = backend.generate(cases)
        baseline_seconds = time.monotonic() - begin
        print('base generation complete', flush=True)
        names = ['model.layers.12.self_attn.o_proj.weight',
                 'model.layers.12.self_attn.q_proj.weight',
                 'model.layers.13.mlp.gate_proj.weight',
                 'model.layers.14.mlp.down_proj.weight']
        parameters = dict(backend.model.named_parameters())
        originals = {name: parameters[name].detach().cpu().clone() for name in names}
        with torch.no_grad():
            for name in names:
                parameters[name][0, 0] += 0.125
        backend.reload_weights(1)
        edited = backend.generate(cases[:1])
        print('edited synchronization complete', flush=True)
        with torch.no_grad():
            for name in names:
                parameters[name].copy_(originals[name])
        # Same revision deliberately exercises the real temporary-original contract.
        backend.reload_weights(1)
        restored = backend.generate(cases)
        assert restored == baseline, 'Rollback changed same-engine greedy generation'
        assert len(acknowledgements) == 2
        assert all(item['names'] == sorted(names) for item in acknowledgements)
        for name in names:
            assert torch.equal(parameters[name].detach().cpu(), originals[name])
        value = dict(complete=True, backend='vllm', lrp_backend='transformers', dtype='float32',
                     startup_seconds=startup, batch_generation_seconds=baseline_seconds,
                     elapsed_seconds=time.monotonic()-started,
                     case_ids=[case.case_id for case in cases],
                     base_token_ids=[list(g.token_ids) for g in baseline],
                     edited_token_ids=[list(g.token_ids) for g in edited],
                     rollback_exact=True, synchronization=acknowledgements,
                     experiment_weights_changed=False)
        d.atomic(d.HERE / 'preflight/gpu_validation.json', value)
        print(json.dumps(value), flush=True)
    finally:
        backend.close()


if __name__ == '__main__':
    main()
