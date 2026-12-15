"""Frozen five-arm layer-range study; each worker starts from the same original model."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = '/data/rongyuan/lrp_model_editing'
REMOTE_STUDY = PurePosixPath(REMOTE_ROOT) / 'runs/midlayer_lrp_study_20261202'
DATA = HERE / 'pilot.jsonl'
FROZEN = HERE / 'code/runs/ifeval_typed_edit_v9/manifest.json'
EXPECTED_BASE = '2e145d188db11dc76ec9a6add9f4af67b54dee060ac23409e03744a25193010b'
ARMS = {'all': list(range(28)), 'middle50': list(range(7,21)),
        'middle_third': list(range(9,18)), 'middle3': [12,13,14], 'late3': [25,26,27]}


def online_config():
    return dict(vote_provider='copilot_sdk', device='cuda:0', max_tokens=4096,
                chunk_size=16, timeout_seconds=3600,
                all_cases=True, fresh_edited_objectives=True)


def audit_lrp_coverage(run_dir, training_ids):
    receipts=[json.loads(path.read_text()) for path in sorted((run_dir/'lrp_measurements').glob('*.json'))]
    cases=[row['case_id'] for entry in receipts for row in entry['cases']]
    if len(receipts)!=7 or sorted(cases)!=sorted(training_ids) or len(set(cases))!=21:
        raise RuntimeError('Incomplete fresh parent LRP coverage: require seven full batches and all 21 cases')
    for entry in receipts:
        if len(entry['cases'])!=3:
            raise RuntimeError('LRP batch size differs')
        for row in entry['cases']:
            path=Path(row['graph_file']).resolve()
            if not path.is_relative_to(run_dir.resolve()) or sha(path)!=row['graph_sha256']:
                raise RuntimeError('LRP coverage graph is missing or changed')
            graph=json.loads(path.read_text())
            if graph['metadata']['current_parent']['candidate_id']!=entry['candidate_id']:
                raise RuntimeError('LRP coverage graph used different weights')
    return dict(complete=True, parent_batches=7, parent_cases=21, case_ids=sorted(cases),
                all_cases=True, fresh_edited_objectives=True)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value, *, frozen=False):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.exists() and frozen:
        if path.read_text(encoding='utf-8') != text:
            raise ValueError(f'Frozen artifact differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def load_frozen():
    return json.loads(FROZEN.read_text(encoding='utf-8'))


def validate_frozen(frozen):
    if sha(DATA) != frozen['dataset_sha256']:
        raise ValueError('Historical dataset bytes differ')
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    lookup = {str(r['key']): r for r in rows}
    splits = frozen['splits']
    ids = [i for name in ('train','development','test') for i in splits[name]]
    if len(lookup) != 197 or len(ids) != len(set(ids)) or set(ids) != set(lookup):
        raise ValueError('Split coverage, duplicates or leakage')
    if [len(splits[s]) for s in ('train','development','test')] != [21,14,162]:
        raise ValueError('Wrong split sizes')
    if len(frozen['batches']) != 7 or [i for b in frozen['batches'] for i in b['ids']] != splits['train']:
        raise ValueError('Batch coverage/order differs')
    for batch in frozen['batches']:
        if len(batch['ids']) != 3 or any(lookup[i]['instruction_id_list'] != [batch['tag']] for i in batch['ids']):
            raise ValueError('Mixed or invalid batch')
    return lookup


def editing_config(arm, frozen):
    if arm not in ARMS:
        raise ValueError(f'Unknown arm: {arm}')
    cfg = copy.deepcopy(frozen['settings']['editing'])
    root = PurePosixPath(REMOTE_ROOT)
    cfg['output_root'] = str(REMOTE_STUDY / 'arms' / arm)
    cfg['data'].update(path=str(REMOTE_STUDY / 'pilot.jsonl'),
                       evaluator_root=str(root/'data/ifeval/official'),
                       nltk_data=str(root/'data/nltk'), edit_case_ids=frozen['splits']['train'])
    cfg['model'].update(name_or_path=str(root/'models/Qwen3-0.6B'),
                        cache_dir=str(root/'temp/huggingface'), device='cuda:0')
    cfg['editor']['numeric_python'] = str(root/'.venv/bin/python')
    cfg['weights']['allowed_layers'] = ARMS[arm]
    return cfg


def prepare():
    frozen = load_frozen()
    validate_frozen(frozen)
    protocol = dict(schema='layer-range-study/v1', date='2026-12-02',
                    arms=ARMS, base_fingerprint=EXPECTED_BASE,
                    dataset_sha256=sha(DATA), historical_manifest_sha256=sha(FROZEN),
                    splits=frozen['splits'], batches=frozen['batches'], epochs=1,
                    iterations=7, gpu_allocator_fraction=0.17,
                    selection='historical FullOnAcceptDevelopment and CoverageFirstMeanDevelopmentRanking',
                    evaluation_note='The historical 162 cases are a reused comparison set, not a new blind test.',
                    predecessor_study='midlayer_study_20261202',
                    online_attribution=online_config(),
                    changes_from_historical=['layer allowlist', 'root-contained paths', 'allocator fraction for concurrency',
                      'fresh per-case LRP including passing controls', 'single Astra localization via Copilot',
                      'fresh edited and matched-parent attribution; LRP overhead recorded separately'])
    write(HERE/'protocol.json', protocol, frozen=True)
    for arm in ARMS:
        write(HERE/'arms'/arm/'editing.json', editing_config(arm, frozen), frozen=True)
    return protocol


class TypedSelection:
    def __init__(self, plan, training_ids):
        self.plan, self.training_ids = plan, set(training_ids)

    def select(self, cases, iteration):
        from autosaddler.v2.core.policies import TaskSelection
        if set(c.case_id for c in cases) != self.training_ids or not 0 <= iteration < 7:
            raise ValueError('Unexpected population or iteration')
        entry = self.plan[iteration]
        return TaskSelection(tuple(entry['ids']), dict(policy='exact_single_instruction',
            iteration=iteration, instruction_type=entry['tag'], epoch=0))


def settings_for(arm):
    from lrp_editing.config import load_config
    from lrp_editing.evolution.settings import EvolutionSettings
    old = load_frozen()['settings']
    arm_dir = HERE/'arms'/arm
    return EvolutionSettings(
        config_path=arm_dir/'editing.json', editing=load_config(arm_dir/'editing.json'),
        autosaddler_root=HERE/'code/external/AutoSaddler',
        manifest_path=arm_dir/'manifest.json', run_root=arm_dir, artifact_root=None,
        epochs=1, batch_size=3, seed=old['seed'],
        session_timeout_seconds=old['session_timeout_seconds'],
        session_retries=old['session_retries'], threads=old['threads'],
        development_size=14, editor_transport='copilot', online_attribution=online_config())


def audit_weights(host, arm, base_hashes):
    from lrp_editing.weights import tensor_hash
    changed = []
    for name, parameter in host.weights.parameters.items():
        digest = tensor_hash(parameter)
        if digest != base_hashes[name]:
            match = re.search(r'(?:^|\.)layers\.(\d+)\.', name)
            if not match or int(match.group(1)) not in ARMS[arm]:
                raise RuntimeError(f'Out-of-range parameter changed: {name}')
            base = host.weights._tensor(name, original=True).cpu().double()
            current = parameter.detach().cpu().double()
            delta = current - base
            changed.append(dict(name=name, layer=int(match.group(1)), sha256=digest,
                                changed_elements=int((delta != 0).sum()),
                                l2=float(delta.norm()), relative_l2=float(delta.norm()/base.norm())))
    return dict(allowed_layers=ARMS[arm], parameters_checked=len(base_hashes),
                out_of_range_changed=0, changed=changed,
                changed_elements=sum(r['changed_elements'] for r in changed))


def run(arm, smoke=False):
    import fcntl
    if Path.cwd().resolve() != Path(REMOTE_ROOT) or not HERE.is_relative_to(Path(REMOTE_ROOT)):
        raise RuntimeError('Run from the approved target project root')
    if os.environ.get('LRP_PROJECT_ROOT') != REMOTE_ROOT or not os.environ.get('LRP_COPILOT_CONFIG_SOURCE'):
        raise RuntimeError('Use the study run_env.sh: project-local SDK configuration is mandatory')
    if os.environ.get('LRP_NUMERIC_SANDBOX') != 'landlock':
        raise RuntimeError('The verified study numerical sandbox must be explicitly selected')
    lock_path = HERE/'arms'/arm/('smoke.lock' if smoke else 'run.lock')
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another worker already owns {arm}') from error
        return _run_locked(arm, smoke)


def _run_locked(arm, smoke=False):
    if Path.cwd().resolve() != Path(REMOTE_ROOT) or not HERE.is_relative_to(Path(REMOTE_ROOT)):
        raise RuntimeError('Run from the approved target project root')
    # Preparation is a coordinator-only mutation; parallel workers only validate it.
    protocol = json.loads((HERE/'protocol.json').read_text())
    frozen = load_frozen()
    validate_frozen(frozen)
    if (protocol['arms'] != ARMS or protocol.get('online_attribution') != online_config()
            or protocol['dataset_sha256'] != sha(DATA)
            or protocol['historical_manifest_sha256'] != sha(FROZEN)
            or protocol['splits'] != frozen['splits']
            or protocol['batches'] != frozen['batches']):
        raise RuntimeError('Prepared protocol differs')
    configured = json.loads((HERE/'arms'/arm/'editing.json').read_text())
    if configured != editing_config(arm, frozen):
        raise RuntimeError('Prepared editing settings differ')
    if not smoke:
        code = json.loads((HERE/'runtime_code_manifest.json').read_text())
        for relative, digest in code.items():
            if sha(HERE/relative) != digest:
                raise RuntimeError(f'Frozen runtime source changed: {relative}')
    conf = settings_for(arm)
    from lrp_editing.evolution.upstream import activate
    activate(conf.autosaddler_root)
    from dataclasses import replace
    import torch
    from lrp_editing.evolution.runtime import EditingHost
    from lrp_editing.evolution.provider import AstraProvider
    from lrp_editing.evolution.comparison import compare_test
    from lrp_editing.weights import tensor_hash

    if not shutil.which('copilot'):
        raise RuntimeError('Copilot executable must be on PATH')
    torch.set_num_threads(conf.threads)
    torch.cuda.set_per_process_memory_fraction(protocol['gpu_allocator_fraction'], 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frozen = load_frozen()
    manifest = dict(schema='layer-range-arm/v1', arm=arm, allowed_layers=ARMS[arm],
                    dataset_path=str(DATA), dataset_sha256=sha(DATA),
                    splits=frozen['splits'], counts=frozen['counts'], batches=frozen['batches'],
                    iterations=7, settings=conf.resolved(),
                    parent='immutable original Qwen3-0.6B', protocol_sha256=sha(HERE/'protocol.json'))
    write(conf.manifest_path, manifest, frozen=True)
    run_dir = conf.run_root / ('smoke' if smoke else 'pilot')
    started = time.time()
    host = EditingHost(conf, manifest, run_dir)
    if host.weights.base_fingerprint != EXPECTED_BASE:
        raise RuntimeError(f'Original model mismatch: {host.weights.base_fingerprint}')
    base_hashes = {n: tensor_hash(p) for n,p in host.weights.parameters.items()}
    write(run_dir/'base_parameter_hashes.json', base_hashes, frozen=True)
    engine = host.build_engine(AstraProvider(host))
    engine.policies = replace(engine.policies, task_selection=TypedSelection(frozen['batches'], frozen['splits']['train']))
    if smoke:
        from lrp_editing.evolution.runtime import generation_record
        case = host.dataset.select([frozen['splits']['train'][0]])[0]
        row = generation_record(host.backend, host.evaluator, case)
        write(run_dir/'generation.json', row)
        write(run_dir/'smoke.json', dict(base_fingerprint=host.weights.base_fingerprint,
                                       case=case.case_id, score=row['score'], elapsed=time.time()-started))
        print(json.dumps({'arm':arm, 'status':'smoke_passed'}), flush=True)
        return
    print(json.dumps({'arm':arm, 'status':'running', 'layers':ARMS[arm]}), flush=True)
    result = engine.run()
    sampled = host.store.events_of_type('BatchSampled')
    if result.iterations != 7 or len(sampled) != 7:
        raise RuntimeError('Incomplete editing epoch')
    for event, batch in zip(sampled, frozen['batches'], strict=True):
        if event.payload['case_ids'] != batch['ids']:
            raise RuntimeError('Batch order changed')
    lrp_coverage=audit_lrp_coverage(run_dir, frozen['splits']['train'])
    write(run_dir/'lrp_coverage.json',lrp_coverage)
    host.space.checkout(result.selected_candidate_id)
    weight_audit = audit_weights(host, arm, base_hashes)
    write(run_dir/'weight_audit.json', weight_audit)
    checkpoint = host.space.export_selected(result.selected_candidate_id)
    comparison = compare_test(host, result, engine.scenario.test_cases)
    # Force selected/base guards after optimization for a paired training summary.
    training = {}
    for label, candidate_id in [('original',host.seed_id),('selected',result.selected_candidate_id)]:
        host.space.checkout(candidate_id)
        ref, guard, _ = host.training_guard(candidate_id)
        training[label] = guard
    write(run_dir/'training_comparison.json', training)
    write(run_dir/'completed.json', dict(arm=arm, iterations=7, selected=result.selected_candidate_id,
          development=result.development_score, test=result.test_score,
          elapsed_seconds=time.time()-started, weight_audit=weight_audit,
          manifest_sha256=sha(conf.manifest_path), lrp_coverage=lrp_coverage, **checkpoint, **comparison))
    print(json.dumps({'arm':arm, 'status':'completed', 'test':result.test_score}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','run','smoke'])
    parser.add_argument('--arm', choices=list(ARMS), default='all')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(), ensure_ascii=False))
    else:
        run(args.arm, smoke=args.action == 'smoke')
