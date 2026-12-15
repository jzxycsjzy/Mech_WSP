"""One additional frozen epoch, rooted exclusively at each E1 selected candidate."""
import argparse
import copy
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time

from warm_start import compare_endpoint_records, install_seed

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = '/data/rongyuan/lrp_model_editing'
REMOTE_STUDY = PurePosixPath(REMOTE_ROOT) / 'runs/midlayer_epoch2_20261204'
DATA = HERE / 'pilot.jsonl'
EXPECTED_BASE = '2e145d188db11dc76ec9a6add9f4af67b54dee060ac23409e03744a25193010b'
MODES = ('online_lrp', 'no_lrp')
ARMS = {'all': list(range(28)), 'middle50': list(range(7, 21)),
        'middle_third': list(range(9, 18)), 'middle3': [12, 13, 14], 'late3': [25, 26, 27]}
SOURCES = {'online_lrp': 'midlayer_lrp_study_20261202', 'no_lrp': 'midlayer_study_20261202'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value, *, frozen=False):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.exists() and frozen:
        if path.read_text(encoding='utf-8') != text:
            raise RuntimeError(f'Frozen artifact differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


@lru_cache(maxsize=2)
def legacy(mode):
    if mode not in MODES:
        raise ValueError(f'Unknown mode: {mode}')
    path = HERE.parent / SOURCES[mode] / 'study.py'
    spec = importlib.util.spec_from_file_location('frozen_epoch1_' + mode, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def online_config():
    return legacy('online_lrp').online_config()


def editing_config(mode, arm):
    source = legacy(mode)
    cfg = source.editing_config(arm, source.load_frozen())
    cfg['output_root'] = str(REMOTE_STUDY / mode / 'arms' / arm)
    cfg['data']['path'] = str(REMOTE_STUDY / 'pilot.jsonl')
    return cfg


def events_at(run_dir):
    path = Path(run_dir) / 'events.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def event_rows(events, event_type):
    return [event for event in events if event['event_type'] == event_type]


def validate_epoch_events(events, batches, seed_id):
    starts = event_rows(events, 'RunStarted')
    if (len(starts) != 1 or starts[0]['payload']['seed_candidate']['candidate_id'] != seed_id or
            starts[0]['payload']['seed_candidate']['parent_ids']):
        raise RuntimeError('E2 population must start only from its selected E1 candidate')
    sampled = event_rows(events, 'BatchSampled')
    completed = event_rows(events, 'IterationCompleted')
    if len(batches) != 7 or len(sampled) != 7 or len(completed) != 7:
        raise RuntimeError('Incomplete second epoch: require exactly seven batches/iterations')
    for i, (event, batch, done) in enumerate(zip(sampled, batches, completed, strict=True)):
        if (event['payload']['iteration'] != i or done['payload']['iteration'] != i or
                event['payload']['case_ids'] != batch['ids']):
            raise RuntimeError('Second-epoch batch coverage/order changed')
    finished = event_rows(events, 'RunCompleted')
    if len(finished) != 1 or finished[0]['payload']['iterations'] != 7:
        raise RuntimeError('Run has not completed exactly seven iterations')
    return dict(complete=True, iterations=7, seed_candidate_id=seed_id)


def artifact_record(root, reference):
    root = Path(root).resolve()
    path = (root / reference['uri']).resolve()
    if not path.is_relative_to(root) or 'sha256:' + sha(path) != reference['sha256']:
        raise RuntimeError('Evaluation artifact escapes its run or checksum differs')
    return read(path)


def audit_lrp_coverage(run_dir, batches, events):
    run_dir = Path(run_dir).resolve()
    receipts = [read(path) for path in sorted((run_dir / 'lrp_measurements').glob('*.json'))]
    by_iteration = {entry['iteration']: entry for entry in receipts}
    if len(receipts) != 7 or set(by_iteration) != set(range(7)):
        raise RuntimeError('Fresh LRP requires seven complete parent batches')
    evaluations = [event for event in event_rows(events, 'EvaluationCompleted')
                   if event['payload']['evaluation']['split'] == 'train' and
                   event['payload']['evaluation']['purpose'] == 'train_before']
    by_eval = {event['payload']['evaluation']['iteration']: event for event in evaluations}
    if len(evaluations) != 7 or set(by_eval) != set(range(7)):
        raise RuntimeError('Fresh LRP must match all seven current-parent training evaluations')
    case_ids, passing = [], 0
    for i, batch in enumerate(batches):
        receipt, event = by_iteration[i], by_eval[i]
        evaluation = event['payload']['evaluation']
        if (receipt['candidate_id'] != evaluation['candidate_id'] or
                receipt['operation_id'] != event['operation_id'] or
                [row['case_id'] for row in receipt['cases']] != batch['ids'] or
                [row['case_id'] for row in evaluation['observations']] != batch['ids']):
            raise RuntimeError('LRP receipt used different parent, operation or batch')
        for row, observation in zip(receipt['cases'], evaluation['observations'], strict=True):
            output = artifact_record(run_dir, observation['output'])
            tokens = output.get('generation', {}).get('token_ids')
            if (observation['candidate_id'] != receipt['candidate_id'] or not isinstance(tokens, list) or
                    hashlib.sha256(json.dumps(tokens).encode()).hexdigest() != row['generated_token_ids_sha256'] or
                    output['score']['strict_prompt'] != row['strict_prompt']):
                raise RuntimeError('LRP receipt generation differs from its evaluated parent')
            path = Path(row['graph_file']).resolve()
            if not path.is_relative_to(run_dir) or sha(path) != row['graph_sha256']:
                raise RuntimeError('LRP graph is missing, changed, or reused from another run')
            graph = read(path)
            if graph['metadata']['current_parent']['candidate_id'] != receipt['candidate_id']:
                raise RuntimeError('LRP graph used different parent weights')
            case_ids.append(row['case_id'])
            passing += int(row['strict_prompt'])
    if len(case_ids) != 21 or len(set(case_ids)) != 21:
        raise RuntimeError('Fresh LRP does not cover all 21 cases exactly once')
    return dict(complete=True, parent_batches=7, parent_cases=21, case_ids=case_ids,
                passing_cases=passing, all_cases=True, fresh_edited_objectives=True)


def evaluation_records(run_dir, events, candidate_id, split, case_ids):
    matches = []
    for event in events:
        if event['event_type'] not in ('EvaluationCompleted', 'TestEvaluationCompleted'):
            continue
        evaluation = event['payload']['evaluation']
        if (evaluation['candidate_id'] == candidate_id and evaluation['split'] == split and
                evaluation['requested_case_ids'] == list(case_ids)):
            matches.append(evaluation)
    if not matches:
        raise RuntimeError(f'Missing full {split} evaluation for candidate {candidate_id}')
    evaluation = matches[-1]
    observations = evaluation['observations']
    if ([row['case_id'] for row in observations] != list(case_ids) or
            any(row['candidate_id'] != candidate_id or row['score'] is None for row in observations)):
        raise RuntimeError('Evaluation has incomplete, repeated or mismatched observations')
    rows = [artifact_record(run_dir, row['output']) for row in observations]
    if any(row.get('score', {}).get('strict_prompt') != bool(observation['score'])
           for row, observation in zip(rows, observations, strict=True)):
        raise RuntimeError('Evaluation scores differ from their generation artifacts')
    compare_endpoint_records(rows, rows, case_ids)
    return rows


def require_resume(events, resume, seed_id):
    starts = event_rows(events, 'RunStarted')
    if starts and not resume:
        raise RuntimeError('Existing E2 optimization requires --resume')
    if starts and (len(starts) != 1 or starts[0]['payload']['seed_candidate']['candidate_id'] != seed_id or
                   starts[0]['payload']['seed_candidate']['parent_ids']):
        raise RuntimeError('Resume belongs to a different seed or inherited population')


def verify_hashes(root, hashes):
    root = Path(root).resolve()
    if not isinstance(hashes, dict) or not hashes:
        raise RuntimeError('Frozen file checksum manifest is empty')
    for relative, digest in hashes.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha(path) != digest:
            raise RuntimeError(f'Frozen file changed or escapes its root: {relative}')


def validate_protocol(mode, *, runtime=True):
    protocol = read(HERE / 'protocol.json')
    source = legacy(mode)
    frozen = source.load_frozen()
    source.validate_frozen(frozen)
    required = dict(schema='epoch2-continuation/v1', arms=ARMS, base_fingerprint=EXPECTED_BASE,
                    dataset_sha256=sha(DATA), splits=frozen['splits'], batches=frozen['batches'],
                    epochs=1, additional_epoch=2, iterations=7, online_attribution=online_config(),
                    seeds_sha256=sha(HERE / 'seeds.json'))
    if any(protocol.get(key) != value for key, value in required.items()) or set(protocol['modes']) != set(MODES):
        raise RuntimeError('E2 protocol differs from the frozen one-epoch continuation')
    if sha(DATA) != frozen['dataset_sha256']:
        raise RuntimeError('E2 dataset differs from the exact E1 bytes')
    if runtime:
        verify_hashes(Path(REMOTE_ROOT), protocol['code_hashes'])
        if protocol.get('source_code_hashes_sha256') != sha(HERE / 'source_code_hashes.json'):
            raise RuntimeError('E1 source checksum manifest changed')
        verify_hashes(Path(REMOTE_ROOT), read(HERE / 'source_code_hashes.json'))
        verify_hashes(HERE, read(HERE / 'runtime_code_manifest.json'))
    return protocol, frozen


def prepare():
    """Coordinator-only config preparation; never loads a model or mutates E1."""
    paths = []
    for mode in MODES:
        validate_protocol(mode, runtime=False)
        for arm in ARMS:
            path = HERE / mode / 'arms' / arm / 'editing.json'
            write(path, editing_config(mode, arm), frozen=True)
            paths.append(str(path))
    return dict(prepared=True, conditions=len(paths), configs=paths)


def source_seed(mode, arm):
    seed = read(HERE / 'seeds.json')['conditions'][f'{mode}/{arm}']
    root = Path(seed['source_run_dir']).resolve()
    expected_root = (Path(REMOTE_ROOT) / 'runs' / SOURCES[mode] / 'arms' / arm / 'pilot').resolve()
    checkpoint = Path(seed['checkpoint']).resolve()
    if root != expected_root or not checkpoint.is_relative_to(root / 'runtime/checkpoints'):
        raise RuntimeError('E1 seed/checkpoint does not belong to its own condition')
    for relative, key in [('completed.json', 'completed_sha256'),
                          ('selected_checkpoint.json', 'selected_checkpoint_sha256'),
                          ('training_comparison.json', 'training_comparison_sha256'),
                          ('comparison/before.json', 'test_before_sha256'),
                          ('comparison/after.json', 'test_after_sha256'),
                          ('events.jsonl', 'events_sha256')]:
        if sha(root / relative) != seed[key]:
            raise RuntimeError(f'Frozen E1 artifact changed: {relative}')
    if (sha(root.parent / 'manifest.json') != seed['source_manifest_sha256'] or
            sha(checkpoint / 'manifest.json') != seed['checkpoint_manifest_sha256'] or
            sha(checkpoint / 'weights.safetensors') != seed['weights_sha256']):
        raise RuntimeError('Frozen E1 source manifest or checkpoint changed')
    selected, completed, manifest = (read(root / 'selected_checkpoint.json'),
                                     read(root / 'completed.json'), read(checkpoint / 'manifest.json'))
    if (selected['candidate_id'] != seed['candidate_id'] or completed['selected'] != seed['candidate_id'] or
            Path(selected['checkpoint']).resolve() != checkpoint or
            selected['base_fingerprint'] != EXPECTED_BASE or manifest['base_fingerprint'] != EXPECTED_BASE or
            manifest['weights_sha256'] != seed['weights_sha256'] or
            sorted(selected['edited_weights']) != sorted(manifest['edited_weights'])):
        raise RuntimeError('E1 selected checkpoint identity is inconsistent')
    return seed


def settings_for(mode, arm):
    import lrp_editing
    expected = (HERE.parent / SOURCES[mode] / 'code/src/lrp_editing').resolve()
    if not Path(lrp_editing.__file__).resolve().is_relative_to(expected):
        raise RuntimeError('PYTHONPATH must select this mode\'s own frozen E1 runtime')
    from lrp_editing.config import load_config
    from lrp_editing.evolution.settings import EvolutionSettings
    old = legacy(mode).load_frozen()['settings']
    arm_dir = HERE / mode / 'arms' / arm
    return EvolutionSettings(
        config_path=arm_dir / 'editing.json', editing=load_config(arm_dir / 'editing.json'),
        autosaddler_root=HERE.parent / SOURCES[mode] / 'code/external/AutoSaddler',
        manifest_path=arm_dir / 'manifest.json', run_root=arm_dir, artifact_root=None,
        epochs=1, batch_size=3, seed=old['seed'], session_timeout_seconds=old['session_timeout_seconds'],
        session_retries=old['session_retries'], threads=old['threads'], development_size=14,
        editor_transport='copilot', online_attribution=online_config() if mode == 'online_lrp' else None)


def endpoint_reproduction(host, seed):
    run_dir, source = host.store.run_dir, Path(seed['source_run_dir'])
    path = run_dir / 'endpoint_reproduction.json'
    if path.exists():
        result = read(path)
        if (not result.get('complete') or result['seed_candidate_id'] != host.seed_id or
                result['source_checkpoint_manifest_sha256'] != seed['checkpoint_manifest_sha256'] or
                result['train']['cases'] != 21 or result['development']['cases'] != 14):
            raise RuntimeError('Existing endpoint reproduction is incomplete or belongs to another seed')
        verify_hashes(run_dir, result['artifact_sha256'])
        return result
    from lrp_editing.evolution.runtime import generation_record
    started = time.monotonic()
    host.space.checkout(host.seed_id)
    _, guard, rollouts = host.training_guard(host.seed_id)
    expected_train = read(source / 'training_comparison.json')['selected']
    if expected_train['candidate_id'] != host.seed_id:
        raise RuntimeError('E1 training endpoint belongs to a different candidate')
    train = compare_endpoint_records(expected_train['records'], guard['records'], host.manifest['splits']['train'])
    expected_dev = evaluation_records(source, events_at(source), host.seed_id, 'development',
                                      host.manifest['splits']['development'])
    dev = []
    for case in host.dataset.select(host.manifest['splits']['development']):
        host.dataset.assert_unchanged()
        dev.append(generation_record(host.backend, host.evaluator, case))
        write(run_dir / 'progress.json', dict(split='development', arm='epoch1_reproduction',
              completed_cases=len(dev), total_cases=14, candidate_id=host.seed_id))
    development = compare_endpoint_records(expected_dev, dev, host.manifest['splits']['development'])
    write(run_dir / 'preflight/training.json', guard)
    write(run_dir / 'preflight/development.json', dev)
    files = ['preflight/training.json', 'preflight/development.json',
             f'training_guards/{host.seed_id[7:]}.json', f'training_guards/{host.seed_id[7:]}.ref.json']
    result = dict(complete=True, seed_candidate_id=host.seed_id,
                  source_checkpoint_manifest_sha256=seed['checkpoint_manifest_sha256'],
                  base_fingerprint=host.weights.base_fingerprint, train=train, development=development,
                  additional_rollouts=rollouts + len(dev), elapsed_seconds=time.monotonic() - started,
                  test_evaluated=False, artifact_sha256={name: sha(run_dir / name) for name in files})
    write(path, result, frozen=True)
    return result


def compare_three_way(host, result, seed):
    """Only called after optimization and its selected-model test have completed."""
    from lrp_editing.evolution.comparison import summarize
    source, run_dir = Path(seed['source_run_dir']), host.store.run_dir
    events = events_at(run_dir)
    if not event_rows(events, 'RunCompleted') or len(event_rows(events, 'TestEvaluationCompleted')) != 1:
        raise RuntimeError('Three-way comparison is locked until E2 selection and test complete')
    ids = host.manifest['splits']['test']
    tests = {'original': read(source / 'comparison/before.json'),
             'epoch1': read(source / 'comparison/after.json'),
             'epoch2': evaluation_records(run_dir, events, result.selected_candidate_id, 'test', ids)}
    for label, rows in tests.items():
        compare_endpoint_records(rows, rows, ids)
        write(run_dir / 'comparison' / f'{label}.json', rows)
    old_train = read(source / 'training_comparison.json')
    host.space.checkout(result.selected_candidate_id)
    _, final_train, _ = host.training_guard(result.selected_candidate_id)
    training = {'original': old_train['original'], 'epoch1': old_train['selected'], 'epoch2': final_train}
    for guard in training.values():
        compare_endpoint_records(guard['records'], guard['records'], host.manifest['splits']['train'])
    write(run_dir / 'training_comparison.json', training)
    pairs = [('original', 'epoch1'), ('epoch1', 'epoch2'), ('original', 'epoch2')]
    summary = dict(complete=True, candidate_ids=dict(original=host.original_seed_id,
                   epoch1=host.seed_id, epoch2=result.selected_candidate_id),
                   test={f'{a}_to_{b}': summarize(tests[a], tests[b]) for a, b in pairs},
                   train={f'{a}_to_{b}': summarize(training[a]['records'], training[b]['records']) for a, b in pairs},
                   source_test_reused=True, test_used_for_optimization=False,
                   evaluation_note='The original/E1 historical 162-case comparison set is reused; it is not a new blind test.')
    original_dev = evaluation_records(source, events_at(source), host.original_seed_id, 'development',
                                      host.manifest['splits']['development'])
    summary['development'] = dict(original=sum(r['score']['strict_prompt'] for r in original_dev) / len(original_dev),
                                  epoch1=seed['development'], epoch2=result.development_score)
    if not all(row['complete'] for split in ('test', 'train') for row in summary[split].values()):
        raise RuntimeError('Incomplete original/E1/E2 metrics')
    write(run_dir / 'comparison/three_way_summary.json', summary)
    return summary


def validate_completion(root, mode, arm):
    root = Path(root)
    run_dir = root / mode / 'arms' / arm / 'pilot'
    marker = read(run_dir / 'completed.json')
    required = dict(complete=True, status='completed', metrics_validated=True,
                    mode=mode, arm=arm, epoch=2, iterations=7, base_fingerprint=EXPECTED_BASE)
    if any(marker.get(key) != value for key, value in required.items()):
        raise RuntimeError('E2 completion marker is invalid or incomplete')
    protocol, seeds = read(root / 'protocol.json'), read(root / 'seeds.json')
    seed = seeds['conditions'][f'{mode}/{arm}']
    if (marker['seed_candidate_id'] != seed['candidate_id'] or
            marker['protocol_sha256'] != sha(root / 'protocol.json') or
            marker['seeds_sha256'] != sha(root / 'seeds.json')):
        raise RuntimeError('Completion provenance differs from the frozen continuation')
    verify_hashes(run_dir, marker['artifact_sha256'])
    mandatory = {'events.jsonl', 'selected_checkpoint.json', 'weight_audit.json', 'endpoint_reproduction.json',
                 'training_comparison.json', 'comparison/original.json', 'comparison/epoch1.json',
                 'comparison/epoch2.json', 'comparison/three_way_summary.json', 'metrics-summary.json'}
    if not mandatory <= set(marker['artifact_sha256']):
        raise RuntimeError('Completion checksum manifest omits required evidence')
    if marker['manifest_sha256'] != sha(run_dir.parent / 'manifest.json'):
        raise RuntimeError('Completed arm manifest changed')
    events = events_at(run_dir)
    validate_epoch_events(events, protocol['batches'], seed['candidate_id'])
    selected = read(run_dir / 'selected_checkpoint.json')
    if (selected['candidate_id'] != marker['selected'] or marker['candidate_id'] != marker['selected'] or
            selected['checkpoint'] != marker['checkpoint']):
        raise RuntimeError('Selected checkpoint differs from completed candidate')
    checkpoint = Path(selected['checkpoint']).resolve()
    if not checkpoint.is_relative_to(run_dir.resolve()):
        raise RuntimeError('Selected checkpoint escapes E2 run')
    for name in ('manifest.json', 'weights.safetensors'):
        if (checkpoint / name).relative_to(run_dir.resolve()).as_posix() not in marker['artifact_sha256']:
            raise RuntimeError('Completion omits exported checkpoint checksum')
    summary = read(run_dir / 'comparison/three_way_summary.json')
    pairs = {'original_to_epoch1', 'epoch1_to_epoch2', 'original_to_epoch2'}
    if (not summary['complete'] or summary.get('test_used_for_optimization') is not False or
            any(set(summary[split]) != pairs for split in ('test', 'train')) or
            any(not row['complete'] or row['requested_cases'] != count
                for split, count in (('test', 162), ('train', 21)) for row in summary[split].values())):
        raise RuntimeError('Completed comparison contains invalid metrics')
    expected_ids = dict(original=marker['original_candidate_id'], epoch1=seed['candidate_id'], epoch2=marker['selected'])
    if summary['candidate_ids'] != expected_ids:
        raise RuntimeError('Completed comparison has inconsistent candidate identities')
    for label in ('original', 'epoch1', 'epoch2'):
        rows = read(run_dir / 'comparison' / f'{label}.json')
        compare_endpoint_records(rows, rows, protocol['splits']['test'])
    training = read(run_dir / 'training_comparison.json')
    for label, candidate_id in expected_ids.items():
        guard = training[label]
        if guard['candidate_id'] != candidate_id:
            raise RuntimeError('Completed training comparison has wrong candidate identity')
        compare_endpoint_records(guard['records'], guard['records'], protocol['splits']['train'])
    endpoint = read(run_dir / 'endpoint_reproduction.json')
    if (not endpoint['complete'] or endpoint['seed_candidate_id'] != seed['candidate_id'] or
            endpoint['train']['cases'] != 21 or endpoint['development']['cases'] != 14):
        raise RuntimeError('Missing successful E1 endpoint reproduction')
    verify_hashes(run_dir, endpoint['artifact_sha256'])
    if (event_rows(events, 'RunCompleted')[0]['payload']['selected_candidate_id'] != marker['selected'] or
            len(event_rows(events, 'OptimizationCompleted')) != 1 or
            event_rows(events, 'OptimizationCompleted')[0]['payload']['candidate_id'] != marker['selected'] or
            len(event_rows(events, 'TestEvaluationCompleted')) != 1 or
            event_rows(events, 'TestEvaluationCompleted')[0]['payload']['evaluation']['candidate_id'] != marker['selected']):
        raise RuntimeError('Completed run, selection and test candidate disagree')
    checkpoint_manifest = read(checkpoint / 'manifest.json')
    if (checkpoint_manifest['base_fingerprint'] != EXPECTED_BASE or
            checkpoint_manifest['weights_sha256'] != sha(checkpoint / 'weights.safetensors') or
            read(run_dir / 'weight_audit.json')['out_of_range_changed'] != 0):
        raise RuntimeError('Exported checkpoint base, weights or layer audit differs')
    if mode == 'online_lrp':
        coverage = audit_lrp_coverage(run_dir, protocol['batches'], events)
        if coverage != marker['lrp_coverage']:
            raise RuntimeError('Completed LRP receipts differ')
    elif list((run_dir / 'lrp_measurements').glob('*.json')):
        raise RuntimeError('No-LRP condition unexpectedly contains LRP receipts')
    return marker


def require_environment():
    if Path.cwd().resolve() != Path(REMOTE_ROOT) or not HERE.is_relative_to(Path(REMOTE_ROOT)):
        raise RuntimeError('Run from the approved target project root')
    if os.environ.get('LRP_PROJECT_ROOT') != REMOTE_ROOT or not os.environ.get('LRP_COPILOT_CONFIG_SOURCE'):
        raise RuntimeError('Source the condition-specific run_env script')
    if os.environ.get('LRP_NUMERIC_SANDBOX') != 'landlock':
        raise RuntimeError('The verified numerical sandbox must be explicitly selected')


def run(mode, arm, *, resume=False, preflight=False):
    require_environment()
    import fcntl
    arm_dir = HERE / mode / 'arms' / arm
    with (arm_dir / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another worker owns {mode}/{arm}') from error
        return _run_locked(mode, arm, resume=resume, preflight=preflight)


def _run_locked(mode, arm, *, resume=False, preflight=False):
    protocol, frozen = validate_protocol(mode)
    if read(HERE / mode / 'arms' / arm / 'editing.json') != editing_config(mode, arm):
        raise RuntimeError('Prepared E2 settings differ from frozen E1 settings')
    seed = source_seed(mode, arm)
    run_dir = HERE / mode / 'arms' / arm / 'pilot'
    if (run_dir / 'completed.json').exists():
        return validate_completion(HERE, mode, arm)
    require_resume(events_at(run_dir), resume, seed['candidate_id'])
    conf = settings_for(mode, arm)
    from lrp_editing.evolution.upstream import activate
    activate(conf.autosaddler_root)
    import torch
    from dataclasses import replace
    from lrp_editing.evolution.runtime import EditingHost
    from lrp_editing.evolution.provider import AstraProvider
    from lrp_editing.weights import tensor_hash
    if not shutil.which('copilot'):
        raise RuntimeError('Copilot executable must be on PATH')
    torch.set_num_threads(conf.threads)
    torch.cuda.set_per_process_memory_fraction(protocol['gpu_allocator_fraction'], 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = dict(schema='epoch2-continuation-arm/v1', mode=mode, arm=arm, epoch=2,
                    allowed_layers=ARMS[arm], dataset_path=str(DATA), dataset_sha256=sha(DATA),
                    splits=frozen['splits'], counts=frozen['counts'], batches=frozen['batches'],
                    iterations=7, settings=conf.resolved(), parent=seed,
                    protocol_sha256=sha(HERE / 'protocol.json'), seeds_sha256=sha(HERE / 'seeds.json'),
                    prompt_epoch_note='Frozen E1 prompts retain local Epoch 1 of 1; this manifest identifies total epoch 2.')
    write(conf.manifest_path, manifest, frozen=True)
    started = time.time()
    host = EditingHost(conf, manifest, run_dir)
    if host.weights.base_fingerprint != EXPECTED_BASE:
        raise RuntimeError('Original model fingerprint differs')
    base_hashes = {name: tensor_hash(parameter) for name, parameter in host.weights.parameters.items()}
    write(run_dir / 'base_parameter_hashes.json', base_hashes, frozen=True)
    warm = install_seed(host, Path(seed['checkpoint']), seed['candidate_id'])
    write(run_dir / 'warm_start.json', warm, frozen=True)
    print(json.dumps(dict(mode=mode, arm=arm, status='reproducing_epoch1', seed=host.seed_id)), flush=True)
    endpoint = endpoint_reproduction(host, seed)
    if preflight:
        print(json.dumps(dict(mode=mode, arm=arm, status='preflight_passed', endpoint_reproduction=endpoint)), flush=True)
        return endpoint
    engine = host.build_engine(AstraProvider(host))
    engine.policies = replace(engine.policies, task_selection=legacy(mode).TypedSelection(frozen['batches'], frozen['splits']['train']))
    print(json.dumps(dict(mode=mode, arm=arm, status='running', epoch=2, seed=host.seed_id)), flush=True)
    result = engine.run()
    events = events_at(run_dir)
    audit = validate_epoch_events(events, frozen['batches'], host.seed_id)
    if result.iterations != 7:
        raise RuntimeError('Incomplete E2 editing epoch')
    coverage = audit_lrp_coverage(run_dir, frozen['batches'], events) if mode == 'online_lrp' else None
    if coverage is not None:
        write(run_dir / 'lrp_coverage.json', coverage)
    host.space.checkout(result.selected_candidate_id)
    weights = legacy(mode).audit_weights(host, arm, base_hashes)
    write(run_dir / 'weight_audit.json', weights)
    checkpoint = host.space.export_selected(result.selected_candidate_id)
    comparison = compare_three_way(host, result, seed)
    names = ['events.jsonl', 'selected_checkpoint.json', 'weight_audit.json', 'endpoint_reproduction.json',
             'training_comparison.json', 'comparison/original.json', 'comparison/epoch1.json',
             'comparison/epoch2.json', 'comparison/three_way_summary.json', 'warm_start.json',
             'base_parameter_hashes.json', 'metrics-summary.json']
    names += [(Path(checkpoint['checkpoint']) / name).relative_to(run_dir).as_posix()
              for name in ('manifest.json', 'weights.safetensors')]
    if coverage is not None:
        names.append('lrp_coverage.json')
    marker = dict(complete=True, status='completed', metrics_validated=True, mode=mode, arm=arm,
                  epoch=2, iterations=7, selected=result.selected_candidate_id,
                  seed_candidate_id=host.seed_id, original_candidate_id=host.original_seed_id,
                  development=result.development_score, test=result.test_score,
                  source_run_dir=seed['source_run_dir'], elapsed_seconds=time.time() - started,
                  protocol_sha256=sha(HERE / 'protocol.json'), seeds_sha256=sha(HERE / 'seeds.json'),
                  manifest_sha256=sha(conf.manifest_path), endpoint_reproduction=endpoint,
                  epoch_audit=audit, weight_audit=weights, lrp_coverage=coverage,
                  summary=str(run_dir / 'comparison/three_way_summary.json'),
                  artifact_sha256={name: sha(run_dir / name) for name in names}, **checkpoint)
    write(run_dir / 'completed.json', marker)
    verified = validate_completion(HERE, mode, arm)
    print(json.dumps(dict(mode=mode, arm=arm, status='completed', test=result.test_score)), flush=True)
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'preflight', 'run', 'validate'])
    parser.add_argument('--mode', choices=MODES, default='online_lrp')
    parser.add_argument('--arm', choices=list(ARMS), default='all')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare()))
    elif args.action == 'validate':
        print(json.dumps(validate_completion(HERE, args.mode, args.arm)))
    else:
        run(args.mode, args.arm, resume=args.resume, preflight=args.action == 'preflight')
