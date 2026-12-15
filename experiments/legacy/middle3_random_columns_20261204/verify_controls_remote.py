"""Independent CPU audit of seeded column placement and represented weights."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path('/data/rongyuan/lrp_model_editing')
HERE = ROOT/'runs/middle3_random_columns_20261204'
NAMES = ['base', 'edited', 'columns_random_00', 'columns_random_01', 'columns_random_02']
SEEDS = [2026120410, 2026120411, 2026120412]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def main():
    if Path.cwd().resolve() != ROOT or Path(__file__).resolve().parent != HERE:
        raise RuntimeError('Audit must run in the approved project and new study')
    if (HERE/'control_verification.json').exists():
        raise RuntimeError('Independent audit already exists; refuse overwrite')
    torch.set_num_threads(4)
    manifest = json.loads((HERE/'controls.json').read_text())
    assert manifest['condition_order'] == NAMES
    assert manifest['seeds'] == SEEDS
    assert sha(HERE/'audit/audited_tensors.safetensors') == manifest['source_audit']['artifact_sha256']
    source = load_file(str(HERE/'audit/audited_tensors.safetensors'), device='cpu')
    evidence = {}
    for ci, condition in enumerate(NAMES[1:]):
        meta = manifest['conditions'][condition]
        tensor_path = (HERE/meta['tensor_file']).resolve()
        assert tensor_path.is_relative_to(HERE) and sha(tensor_path) == meta['tensor_sha256']
        actual = load_file(str(tensor_path), device='cpu')
        assert set(actual) == {f'model.layers.{layer}.mlp.down_proj.weight' for layer in (12, 13)}
        evidence[condition] = {}
        for layer in (12, 13):
            name, prefix = f'model.layers.{layer}.mlp.down_proj.weight', f'L{layer}'
            base, edited = source[prefix+'.base'], source[prefix+'.edited']
            real = edited.double()-base.double()
            assert torch.equal(real, source[prefix+'.delta_fp64'])
            src = sorted(source[prefix+'.columns'].tolist())
            assert base.dtype == edited.dtype == actual[name].dtype == torch.float32
            assert list(base.shape) == [1024, 3072] and len(src) == 128
            audit = meta['norms'][name]
            if condition == 'edited':
                dst, scale, expected = src, 1.0, edited
            else:
                seed = SEEDS[ci-1]
                assert meta['seed'] == seed and meta['family'] == 'column_permutation'
                message = f'middle3-random-columns/v1|column_permutation|{seed}|{name}'
                subseed = int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], 'big') & ((1<<63)-1)
                generator = torch.Generator(device='cpu').manual_seed(subseed)
                dst = torch.randperm(base.shape[1], generator=generator)[:128].tolist()
                assert audit['source_columns'] == src
                assert audit['destination_columns'] == dst
                assert len(set(dst)) == 128
                scale = audit['scale']
                assert isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0
                expected = base.clone()
                expected[:, dst] = (base[:, dst].double()+scale*real[:, src]).float()
                assert audit['overlap_count'] == len(set(src)&set(dst))
                assert audit['fixed_points'] == sum(a == b for a, b in zip(src, dst))
            assert same_bits(actual[name], expected), (condition, name, 'mapped values differ')
            mask = torch.ones(base.shape[1], dtype=torch.bool)
            mask[dst] = False
            assert same_bits(actual[name][:, mask], base[:, mask])
            delta = actual[name].double()-base.double()
            support = torch.nonzero(torch.any(delta != 0, dim=0)).flatten().tolist()
            assert support == sorted(dst) == audit['support_columns']
            assert len(support) == 128
            observed = float(torch.linalg.vector_norm(delta))
            wanted = float(torch.linalg.vector_norm(real))
            relative = abs(observed-wanted)/wanted
            assert relative <= 1e-6
            assert math.isclose(observed, audit['effective_frobenius'], rel_tol=1e-12)
            assert hashlib.sha256(actual[name].contiguous().numpy().tobytes()).hexdigest() == meta['parameter_hashes'][name]
            evidence[condition][name] = dict(effective_frobenius=observed, expected_frobenius=wanted,
                relative_error=relative, scale=scale, changed_columns=128,
                overlap_count=len(set(src)&set(dst)), fixed_points=sum(a == b for a, b in zip(src, dst)),
                mapped_values_bitwise_verified=True, outside_columns_bitwise_unchanged=True)
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, verified_at_utc=datetime.now(timezone.utc).isoformat(),
        controls_sha256=sha(HERE/'controls.json'), verifier_sha256=sha(Path(__file__)),
        source_tensor_sha256=sha(HERE/'audit/audited_tensors.safetensors'), conditions=evidence)
    with (HERE/'control_verification.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
