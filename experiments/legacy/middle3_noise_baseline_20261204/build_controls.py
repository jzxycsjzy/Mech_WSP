"""Freeze the approved five unselected Gaussian factor edits and exact negation.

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
HERE = ROOT / 'runs/middle3_noise_baseline_20261204'
ORDER = ['base', 'edited', *[f'noise_random_{i:02d}' for i in range(5)], 'negative']
SEEDS = [2026120400 + i for i in range(5)]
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
    text = f'middle3-noise/v1|gaussian_rank1|{seed}|{name}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') & ((1 << 63) - 1)


def audit_target(base, target, real_delta, columns):
    if base.dtype != torch.float32 or target.dtype != torch.float32 or base.shape != target.shape:
        raise ValueError('Targets and base must be equal-shape FP32 tensors')
    if not torch.isfinite(target).all():
        raise ValueError('Nonfinite target')
    delta = target.double() - base.double()
    support = torch.nonzero(torch.any(delta != 0, dim=0)).flatten().tolist()
    if support != sorted(columns):
        raise ValueError('Effective changed columns differ from exact real support')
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
    generator = torch.Generator(device='cpu').manual_seed(subseed(seed, name))
    r = torch.randn(base.shape[0], generator=generator, dtype=torch.float64)
    k = torch.randn(len(columns), generator=generator, dtype=torch.float64)
    r /= torch.linalg.vector_norm(r)
    k /= torch.linalg.vector_norm(k)
    patch = r[:, None] * k[None, :]
    wanted = torch.linalg.vector_norm(real_delta).item()
    scale = wanted / torch.linalg.vector_norm(patch).item()
    history = []
    for _ in range(8):
        target = base.clone()
        target[:, columns] = (base[:, columns].double() + scale * patch).float()
        actual = torch.linalg.vector_norm(target.double() - base.double()).item()
        error = abs(actual - wanted) / wanted
        history.append(dict(scale=scale, effective_frobenius=actual, relative_error=error))
        if error <= TOLERANCE:
            audit = audit_target(base, target, real_delta, columns)
            audit.update(seed=seed, subseed=subseed(seed, name), intended_rank=1,
                calibration=history, r_sha256=tensor_sha(r), k_sha256=tensor_sha(k))
            return target, audit
        if actual <= 0 or not math.isfinite(actual):
            break
        scale *= wanted / actual
    raise ValueError('Finite weight-only norm calibration failed; do not resample')


def negative_target(base, real_delta):
    return (base.double() - real_delta).float()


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
        if len(tensors[prefix+'.columns']) != 128 or not entry['source_patch']['source_and_dose_reproduce_selected_bitwise']:
            raise ValueError('Real edit support or patch replay differs')
    controls = dict(schema='middle3-noise-controls/v1', condition_order=ORDER,
        seeds=SEEDS, rng=dict(library='torch', version=torch.__version__, device='cpu', dtype='float64',
            distribution='independent normalized standard Gaussian r and k outer product',
            subseed='sha256 UTF8 middle3-noise/v1|gaussian_rank1|{seed}|{tensor_name}; first 8 bytes big endian masked to 63 bits'),
        source_audit=dict(path='audit/source.json', sha256=sha(source_path),
            artifact='audit/audited_tensors.safetensors', artifact_sha256=SOURCE_TENSOR_SHA),
        factory=dict(python=platform.python_version(), torch=torch.__version__,
            source_sha256=sha(Path(__file__)), score_independent=True), conditions={})
    seen = set()
    for condition in ORDER:
        entry = dict(tensor_file=None, tensor_sha256=None, parameter_hashes=dict(weights['base_parameter_hashes']),
            norms={}, family='base' if condition=='base' else 'real' if condition=='edited' else 'negated' if condition=='negative' else 'gaussian_rank1',
            seed=SEEDS[int(condition[-2:])] if condition.startswith('noise_random_') else None)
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
                elif condition == 'negative':
                    target = negative_target(base, delta)
                    if not torch.equal(target, tensors[prefix+'.negative_target']):
                        raise ValueError('Negation disagrees with independent audit')
                    audit = audit_target(base, target, delta, columns)
                    audit['requested_definition'] = 'float32(float64(base)-exact_observed_delta)'
                    audit['deviation_from_exact_negative_frobenius'] = float(torch.linalg.vector_norm(target.double()-base.double()+delta))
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
