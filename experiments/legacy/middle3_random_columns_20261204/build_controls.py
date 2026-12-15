"""Freeze three unselected column permutations of the exact observed real edit.

CPU only. Matching uses represented FP32 weights subtracted in FP64; it never
reads a model response or a score. Existing artifacts are never overwritten.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import os

import torch
from safetensors.torch import load_file, save_file

ROOT = Path('/data/rongyuan/lrp_model_editing')
HERE = ROOT / 'runs/middle3_random_columns_20261204'
ORDER = ['base', 'edited', *[f'columns_random_{i:02d}' for i in range(3)]]
SEEDS = [2026120410 + i for i in range(3)]
TOLERANCE = 1e-6
SOURCE_TENSOR_SHA = '8c7e64a8b6189c23e5baaace7591f65b3a89216c9b64ef7ceab41bdabd181a78'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def subseed(seed, name):
    text = f'middle3-random-columns/v1|column_permutation|{seed}|{name}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') & ((1 << 63) - 1)


def audit_target(base, target, real_delta, columns):
    if base.dtype != torch.float32 or target.dtype != torch.float32 or base.shape != target.shape:
        raise ValueError('Targets and base must be equal-shape FP32 tensors')
    if not torch.isfinite(target).all():
        raise ValueError('Nonfinite target')
    delta = target.double() - base.double()
    support = torch.nonzero(torch.any(delta != 0, dim=0)).flatten().tolist()
    if support != sorted(columns):
        raise ValueError('Effective changed columns differ from requested support')
    outside = sorted(set(range(base.shape[1])) - set(columns))
    if not torch.equal(target[:, outside].view(torch.int32), base[:, outside].view(torch.int32)):
        raise ValueError('Weights outside requested columns changed bitwise')
    norm = torch.linalg.vector_norm(delta).item()
    expected = torch.linalg.vector_norm(real_delta).item()
    error = abs(norm - expected) / expected
    if not math.isfinite(error) or error > TOLERANCE:
        raise ValueError(f'Effective norm mismatch: {error}')
    return dict(effective_frobenius=norm, expected_frobenius=expected,
        frobenius_relative_tolerance=TOLERANCE, relative_error=error,
        support_columns=support, changed_columns=len(support),
        changed_elements=int(torch.count_nonzero(delta)),
        cosine_to_real=float(torch.sum(delta * real_delta) / (norm * expected)),
        max_abs_change=float(delta.abs().max()), shape=list(target.shape),
        dtype='float32', delta_definition='float64(final_FP32)-float64(base_FP32)')


def random_target(base, real_delta, columns, seed, name):
    if (base.dtype != torch.float32 or real_delta.dtype != torch.float64
            or base.ndim != 2 or base.shape != real_delta.shape
            or not torch.isfinite(base).all() or not torch.isfinite(real_delta).all()):
        raise ValueError('Source tensors must be finite equal-shape FP32 base and FP64 observed delta')
    observed = torch.nonzero(torch.any(real_delta != 0, dim=0)).flatten().tolist()
    if (not columns or any(type(column) is not int for column in columns)
            or columns != observed):
        raise ValueError('Source columns must equal sorted exact observed support')
    generator = torch.Generator(device='cpu').manual_seed(subseed(seed, name))
    # Draw once, keep its order, and never redraw during norm calibration.
    destination = torch.randperm(base.shape[1], generator=generator, device='cpu')[:len(columns)].tolist()
    patch = real_delta[:, columns]
    wanted = torch.linalg.vector_norm(real_delta).item()
    scale = 1.0
    history = []
    for _ in range(8):
        target = base.clone()
        target[:, destination] = (base[:, destination].double() + scale * patch).float()
        actual = torch.linalg.vector_norm(target.double() - base.double()).item()
        error = abs(actual - wanted) / wanted
        history.append(dict(scale=scale, effective_frobenius=actual, relative_error=error))
        if error <= TOLERANCE:
            audit = audit_target(base, target, real_delta, destination)
            residual = target[:, destination].double() - base[:, destination].double() - scale * patch
            residual_norm = float(torch.linalg.vector_norm(residual))
            overlap = sorted(set(columns) & set(destination))
            audit.update(seed=seed, subseed=subseed(seed, name), source_columns=list(columns),
                destination_columns=destination, overlap_columns=overlap, overlap_count=len(overlap),
                fixed_points=sum(source == target for source, target in zip(columns, destination)),
                scale=scale, calibration=history,
                rounding_residual_frobenius=residual_norm,
                rounding_residual_relative_frobenius=residual_norm / wanted,
                rounding_residual_max_abs=float(residual.abs().max()),
                requested_definition='float32(float64(base[:,destination])+scale*observed_delta_fp64[:,source])')
            return target, audit
        if actual <= 0 or not math.isfinite(actual):
            break
        scale *= wanted / actual
    raise ValueError('Finite weight-only norm calibration failed; do not resample')


def write_new(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(contents)
        f.flush()
        os.fsync(f.fileno())


def build(out):
    if out.resolve() != HERE or Path.cwd().resolve() != ROOT:
        raise ValueError('Run only in approved project root and fixed new study directory')
    if (out / 'controls.json').exists() or (out / 'protocol.json').exists():
        raise ValueError('Controls already exist or protocol is frozen; refusing regeneration')
    import runner
    weights = runner.load_weights_metadata()
    source_path = out / 'audit/source.json'
    source = json.loads(source_path.read_text())
    artifact = out / 'audit/audited_tensors.safetensors'
    if sha(artifact) != SOURCE_TENSOR_SHA or source['artifact']['sha256'] != SOURCE_TENSOR_SHA:
        raise ValueError('Audited source file identity mismatch')
    tensors = load_file(str(artifact), device='cpu')
    if set(tensors) != set(source['artifact']['tensor_keys']):
        raise ValueError('Audited tensor inventory mismatch')
    for key, value in tensors.items():
        if tensor_sha(value) != source['artifact']['tensor_keys'][key]['sha256']:
            raise ValueError(f'Audited tensor content mismatch: {key}')
    for layer in (12, 13):
        prefix = f'L{layer}'
        entry = source['layers'][str(layer)]
        name = entry['parameter']
        base, edited = tensors[prefix+'.base'], tensors[prefix+'.edited']
        if list(base.shape) != [1024, 3072] or base.dtype != torch.float32:
            raise ValueError('Unexpected real parameter shape or dtype')
        if (tensor_sha(base) != weights['base_parameter_hashes'][name]
                or tensor_sha(edited) != weights['edited_parameter_hashes'][name]):
            raise ValueError('Audited source tensors differ from historical model')
        if not torch.equal(edited.double()-base.double(), tensors[prefix+'.delta_fp64']):
            raise ValueError('Observed displacement differs from audited real tensors')
        observed_columns = torch.nonzero(torch.any(tensors[prefix+'.delta_fp64'] != 0, dim=0)).flatten().tolist()
        if (len(observed_columns) != 128 or observed_columns != sorted(tensors[prefix+'.columns'].tolist())
                or not entry['source_patch']['source_and_dose_reproduce_selected_bitwise']):
            raise ValueError('Real edit support or patch replay differs')
    controls = dict(schema='middle3-random-columns-controls/v1', condition_order=ORDER,
        seeds=SEEDS, rng=dict(library='torch', version=torch.__version__, device='cpu',
            distribution='uniform without replacement; torch.randperm(3072)[:128]; retain draw order',
            subseed='sha256 UTF8 middle3-random-columns/v1|column_permutation|{seed}|{tensor_name}; first 8 bytes big endian masked to 63 bits',
            source_order='ascending observed nonzero columns', resample=False, allow_source_overlap=True),
        source_audit=dict(path='audit/source.json', sha256=sha(source_path),
            artifact='audit/audited_tensors.safetensors', artifact_sha256=SOURCE_TENSOR_SHA),
        factory=dict(python=platform.python_version(), torch=torch.__version__,
            source_sha256=sha(Path(__file__)), score_independent=True), conditions={})
    seen = set()
    for condition in ORDER:
        entry = dict(tensor_file=None, tensor_sha256=None, parameter_hashes=dict(weights['base_parameter_hashes']),
            norms={}, family='base' if condition=='base' else 'real' if condition=='edited' else 'column_permutation',
            seed=SEEDS[int(condition[-2:])] if condition.startswith('columns_random_') else None)
        targets = {}
        if condition != 'base':
            for layer in (12, 13):
                prefix = f'L{layer}'
                name = source['layers'][str(layer)]['parameter']
                base, delta = tensors[prefix+'.base'], tensors[prefix+'.delta_fp64']
                columns = sorted(tensors[prefix+'.columns'].tolist())
                if condition == 'edited':
                    target = tensors[prefix+'.edited']
                    audit = audit_target(base, target, delta, columns)
                else:
                    target, audit = random_target(base, delta, columns, entry['seed'], name)
                targets[name] = target.contiguous()
                entry['parameter_hashes'][name] = tensor_sha(target)
                entry['norms'][name] = audit
            identity = tuple(entry['parameter_hashes'][name] for name in sorted(targets))
            if identity in seen:
                raise ValueError('Duplicate condition weights; do not resample')
            seen.add(identity)
            relative = f'controls/{condition}.safetensors'
            target_path = out / relative
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists():
                raise ValueError(f'Refusing existing target {relative}')
            stage = target_path.with_suffix('.safetensors.tmp')
            save_file(targets, str(stage))
            with stage.open('rb') as f:
                os.fsync(f.fileno())
            stage.replace(target_path)
            loaded = load_file(str(target_path), device='cpu')
            if any(tensor_sha(loaded[name]) != entry['parameter_hashes'][name] for name in targets):
                raise ValueError('Serialized control failed tensor identity check')
            entry.update(tensor_file=relative, tensor_sha256=sha(target_path))
        entry['combined_frobenius'] = math.sqrt(sum(v['effective_frobenius']**2 for v in entry['norms'].values()))
        controls['conditions'][condition] = entry
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only builder unexpectedly initialized CUDA')
    runner.validate_controls(controls, out, weights)
    write_new(out / 'controls.json', json.dumps(controls, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return {c:dict(combined_frobenius=e['combined_frobenius'], seed=e['seed'],
        relative_errors={n:a['relative_error'] for n,a in e['norms'].items()}) for c,e in controls['conditions'].items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(build(args.out), indent=2))
