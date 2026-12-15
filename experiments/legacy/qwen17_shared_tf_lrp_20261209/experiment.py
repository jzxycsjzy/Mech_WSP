"""Frozen Qwen3-1.7B middle3 experiment and post-selection endpoint evaluation."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time

import detached as d
from configure import build_configs, validate_protocol

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results/epoch1'
LAYERS = [12, 13, 14]
BATCH_OFFSET = 1
NEW_ITERATIONS = 72 - BATCH_OFFSET


def frozen(path, value):
    if path.exists():
        if d.load(path) != value:
            raise RuntimeError(f'Frozen artifact differs: {path}')
    else:
        d.atomic(path, value)


def runtime():
    d.assert_context()
    import lrp_editing
    if not Path(lrp_editing.__file__).resolve().is_relative_to(HERE / 'code/src'):
        raise RuntimeError('PYTHONPATH must select this experiment source snapshot')
    from lrp_editing.evolution.settings import load_settings
    from lrp_editing.evolution.upstream import activate
    settings = load_settings(HERE / 'evolution.json')
    activate(settings.autosaddler_root)
    if settings.batches_per_epoch != 72 or settings.iterations != NEW_ITERATIONS or settings.epochs != 1:
        raise RuntimeError('Require the remaining71 batches of the frozen72-batch epoch')
    return settings


def data_protocol():
    data = d.load(HERE / 'data_protocol.json')
    validate_protocol(data)
    d.verify_files(HERE, data['file_sha256'])
    editing, evolution = build_configs(d.load(HERE / 'source_settings.json'), data)
    if d.load(HERE / 'editing.json') != editing or d.load(HERE / 'evolution.json') != evolution:
        raise RuntimeError('Runtime config differs from the frozen source policy')
    rows = [json.loads(line) for line in (HERE / data['dataset_path']).read_text().splitlines()]
    by_id = {str(row['key']): row for row in rows}
    if len(by_id) != 541:
        raise RuntimeError('Require all 541 unique historical rows')
    for batch in data['training_batches']:
        if len({by_id[case]['instruction_id_list'][0] for case in batch}) != 1:
            raise RuntimeError('Mixed primary constraints in a training batch')
    if (HERE / 'migration/shared_history.json').exists():
        from migration.bootstrap_shared import verify_import
        verify_import(HERE, d.ROOT)
    return data


def model_provenance(settings):
    model = Path(settings.editing.model.name_or_path).resolve()
    if not model.is_relative_to(d.ROOT) or model != d.ROOT / 'models/Qwen3-1.7B':
        raise RuntimeError('Model source must be the approved immutable local Qwen3-1.7B')
    config = d.load(model / 'config.json')
    if config.get('num_hidden_layers') != 28 or config.get('hidden_size') != 2048:
        raise RuntimeError('Unexpected Qwen3-1.7B architecture')
    index = model / 'model.safetensors.index.json'
    if index.exists() and not index.resolve().is_relative_to(model):
        raise RuntimeError('Model shard index escapes immutable source')
    weights = d.load(index)['weight_map'] if index.exists() else None
    shards = sorted(set(weights.values())) if weights else [p.name for p in model.glob('*.safetensors')]
    if not shards:
        raise RuntimeError('Model shards missing')
    headers, files = {}, {}
    for name in shards:
        path = (model / name).resolve()
        if not path.is_relative_to(model) or Path(name).suffix != '.safetensors':
            raise RuntimeError('Model shard escapes immutable model source')
        with path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            if not 0 < length < 64 * 1024**2:
                raise RuntimeError('Invalid safetensors header size')
            header = json.loads(stream.read(length))
        for tensor, meta in header.items():
            if tensor == '__metadata__':
                continue
            if tensor in headers or (weights is not None and weights.get(tensor) != name):
                raise RuntimeError('Duplicate tensor or shard index mismatch')
            headers[tensor] = meta
        files[str(path)] = d.sha(path)
    if weights is not None and set(headers) != set(weights):
        raise RuntimeError('Model index and shard tensors differ')
    hidden, intermediate = config['hidden_size'], config['intermediate_size']
    heads, kv = config['num_attention_heads'], config['num_key_value_heads']
    head_dim = config.get('head_dim', hidden // heads)
    shapes = {'self_attn.q_proj.weight': [heads * head_dim, hidden],
              'self_attn.k_proj.weight': [kv * head_dim, hidden],
              'self_attn.v_proj.weight': [kv * head_dim, hidden],
              'self_attn.o_proj.weight': [hidden, heads * head_dim],
              'mlp.up_proj.weight': [intermediate, hidden],
              'mlp.gate_proj.weight': [intermediate, hidden],
              'mlp.down_proj.weight': [hidden, intermediate]}
    for layer in range(28):
        for suffix, shape in shapes.items():
            key = f'model.layers.{layer}.{suffix}'
            if headers.get(key, {}).get('shape') != shape:
                raise RuntimeError(f'Model tensor shape differs: {key}')
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json'):
        path = (model / name).resolve()
        if not path.is_relative_to(model):
            raise RuntimeError('Model metadata escapes source directory')
        files[str(path)] = d.sha(path)
    if index.exists():
        files[str(index)] = d.sha(index)
    return dict(model=str(model), num_hidden_layers=28, hidden_size=hidden,
                tensor_count=len(headers), allowed_layers=LAYERS, source_sha256=files)


def prepare():
    settings = runtime()
    data = data_protocol()
    from lrp_editing.evolution.settings import prepared_manifest
    manifest = prepared_manifest(settings)
    write = frozen if (HERE / 'readiness.json').exists() else d.atomic
    write(HERE / 'manifest.json', manifest)
    write(HERE / 'model_provenance.json', model_provenance(settings))
    write(HERE / 'protocol.json', dict(schema='qwen17-middle3-shared-tf-experiment/v1', epochs=1,
        iterations=NEW_ITERATIONS, inherited_batches=BATCH_OFFSET, imported_completed_iterations=19,
        resumed_iterations=52, completed_global_batches_at_cutover=20,
        total_batches=72, counts=data['counts'], allowed_layers=LAYERS, parent_gpu_fraction=0.65,
        vllm_gpu_fraction=0.25, deadline_seconds=7 * 86400,
        data_protocol_sha256=d.sha(HERE / 'data_protocol.json'),
        source_release='0b20c95', model='Qwen3-1.7B',
        method='Shared resident Transformers editing, search generation and AttnLRP; official vLLM batch/DEV/TEST gates; middle3 prebuild and lazy outer edges; all-passed official batches skip LRP',
        acceptance='mini-batch official strict net improvement, then full DEV strict improvement over the accepted incumbent; no full-TRAIN gate',
        final_selection='development only; original162 TEST isolated until selection is frozen'))
    return dict(prepared=True, counts=manifest['counts'], iterations=NEW_ITERATIONS, inherited_batches=BATCH_OFFSET, model_loaded=False)


def freeze_readiness():
    d.assert_context()
    prepare()
    from migration.bootstrap_shared import verify_import
    history = verify_import(HERE, d.ROOT, full_graphs=True)
    checks = d.load(HERE / 'preflight/tests.json')
    if checks.get('status') != 'passed' or not checks.get('commands') or any(
        row.get('exit_code') != 0 for row in checks['commands']
    ):
        raise RuntimeError('Current shared-backend regression tests must pass before launch')
    for row in checks['commands']:
        if d.sha(d.contained(row['log'], HERE)) != row['log_sha256']:
            raise RuntimeError('Test log changed after validation')
    gpu = d.load(HERE / 'preflight/shared_validation.json')
    required_checks = ('complete', 'shared_single_model', 'no_resident_model_reload',
        'generation_after_lrp_and_failure_exact', 'edit_and_rollback_exact',
        'lazy_outer_and_cache_verified', 'vllm_boundary_sync_verified')
    if (any(gpu.get(key) is not True for key in required_checks)
            or gpu.get('experiment_weights_changed') is not False
            or not isinstance(gpu.get('forward_max_abs_error'), (int, float))
            or not math.isfinite(gpu['forward_max_abs_error'])
            or not isinstance(gpu.get('isolated_equivalence'), dict)
            or not isinstance(gpu.get('repeat_equivalence'), dict)):
        raise RuntimeError('Current shared resident GPU validation is incomplete')
    d.verify_files(HERE, gpu['source_sha256'])
    if not gpu.get('evidence_sha256'):
        raise RuntimeError('Shared GPU proof has no immutable evidence')
    for absolute, checksum in gpu['evidence_sha256'].items():
        if d.sha(d.contained(absolute, HERE)) != checksum:
            raise RuntimeError('Shared GPU evidence changed')
    names = ['configure.py', 'experiment.py', 'controller.py', 'detached.py', 'run_env.sh',
             'source_settings.json', 'data_protocol.json', 'editing.json', 'evolution.json',
             'manifest.json', 'model_provenance.json', 'protocol.json',
             'preflight/shared_validation.json', 'preflight/tests.json',
             'continuation.py', 'migration/bootstrap_shared.py', 'migration/shared_history.json',
             'migration/imported_events.jsonl', 'test_shared_migration.py', 'shared_gpu_validate.py']
    paths = [HERE / name for name in names]
    paths += [p for p in (HERE / 'code').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [HERE / relative for relative in data_protocol()['file_sha256']]
    paths += [HERE / relative for relative in history['source_context_sha256']]
    paths += [RESULTS / relative for relative in history['copied_artifact_sha256']]
    value = dict(schema_version=1, ready=True,
        file_sha256={str(path.relative_to(HERE)).replace('\\', '/'): d.sha(path) for path in sorted(set(paths))})
    frozen(HERE / 'readiness.json', value)
    return dict(ready=True, readiness_sha256=d.sha(HERE / 'readiness.json'), files=len(value['file_sha256']))


def host_setup(settings, manifest, directory, transition_hook=None):
    import torch
    from lrp_editing.evolution.runtime import EditingHost
    torch.set_num_threads(settings.threads)
    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return EditingHost(settings, manifest, directory, transition_hook=transition_hook)


def smoke():
    settings = runtime()
    data_protocol()
    from lrp_editing.evolution.settings import validate_prepared
    from lrp_editing.evolution.runtime import generation_record
    from lrp_editing.evolution.copilot_localizer import CopilotLocalizer
    manifest = validate_prepared(settings)
    directory = HERE / 'preflight/smoke_run'
    marker = HERE / 'preflight/smoke.json'
    if marker.exists():
        prior = d.load(marker)
        if prior.get('complete') and d.sha(d.contained(prior['graph_file'])) == prior['graph_sha256']:
            return prior
        raise RuntimeError('Existing smoke evidence is invalid')
    # A tiny structured request verifies the same SDK/model/auth route even if
    # this target-model example happens to pass and needs no failure localization.
    localizer = CopilotLocalizer(HERE / 'preflight/auth', HERE / 'preflight/auth/usage.jsonl')
    vote = localizer.vote('error_vote', 'Return JSON with token_index:0 and a nonempty explanation.',
        {'token_table': [{'index': 0, 'id': 11, 'text': ','}]}, 'token_index', lambda i: i == 0)
    if vote['valid_votes'] != 1:
        raise RuntimeError('Structured Copilot authentication probe failed')
    host = host_setup(settings, manifest, directory)
    started = time.monotonic()
    case = host.dataset.select([manifest['splits']['train'][0]])[0]
    row = generation_record(host.backend, host.evaluator, case)
    d.atomic(directory / 'generation.json', row)
    artifact = host.attributions(host.seed_id, [row])[0]
    if artifact.status != 'provided' or not artifact.graph_file or d.sha(artifact.graph_file) != artifact.graph_sha256:
        raise RuntimeError('Actual current-parent smoke did not produce verified LRP')
    value = dict(complete=True, model='Qwen3-1.7B', candidate_id=host.seed_id,
        base_fingerprint=host.weights.base_fingerprint, case_id=case.case_id,
        strict_prompt=row['score']['strict_prompt'], graph_file=artifact.graph_file,
        graph_sha256=artifact.graph_sha256, generation_sha256=d.sha(directory / 'generation.json'),
        elapsed_seconds=time.monotonic() - started, editor_patch_performed=False,
        model_provenance_sha256=d.sha(HERE / 'model_provenance.json'),
        editing_config_sha256=d.sha(HERE / 'editing.json'))
    d.atomic(marker, value)
    return value


def validate_endpoint(value, candidate_id, case_ids):
    if value.get('candidate_id') != candidate_id or value.get('case_ids') != list(case_ids):
        raise ValueError('Endpoint belongs to another candidate or ordered split')
    rows = value.get('records', [])
    if [row.get('case_id') for row in rows] != list(case_ids) or any('score' not in row or 'generation' not in row for row in rows):
        raise ValueError('Endpoint records are incomplete or reordered')
    return rows


def endpoint(host, split, label, candidate_id, *, supplied=None):
    from lrp_editing.evolution.runtime import generation_record
    if not host.store.events_of_type('RunCompleted'):
        raise RuntimeError('Final endpoints are locked until optimization and selection complete')
    ids = host.manifest['splits'][split]
    path = RESULTS / 'final_evaluation' / split / f'{label}.json'
    if path.exists():
        return validate_endpoint(d.load(path), candidate_id, ids)
    host.space.checkout(candidate_id)
    rows = []
    if supplied is None and hasattr(host.backend, 'prefetch'):
        pending = tuple(case for index, case in enumerate(host.dataset.select(ids))
                        if not (path.parent / label / f'{index:04d}.json').exists())
        host.backend.prefetch(pending)
    for index, case in enumerate(host.dataset.select(ids)):
        host.dataset.assert_unchanged()
        part = path.parent / label / f'{index:04d}.json'
        if supplied is not None:
            row = supplied[index]
        elif part.exists():
            value = d.load(part)
            row = validate_endpoint(value, candidate_id, [case.case_id])[0]
        else:
            row = generation_record(host.backend, host.evaluator, case)
            d.atomic(part, dict(candidate_id=candidate_id, case_ids=[case.case_id], records=[row]))
        if row.get('case_id') != case.case_id or row.get('case_fingerprint') != case.fingerprint:
            raise RuntimeError('Final endpoint reused another case or changed input')
        rows.append(row)
        d.atomic(RESULTS / 'progress.json', dict(phase='final_evaluation', split=split, arm=label,
            candidate_id=candidate_id, completed_cases=len(rows), total_cases=len(ids), updated_at=d.now()))
    value = dict(candidate_id=candidate_id, case_ids=ids, records=rows,
        after_optimization=True, split=split,
        interpretation='Training exposed; development selected; test held out from this run but historically reused.')
    validate_endpoint(value, candidate_id, ids)
    d.atomic(path, value)
    return rows


def artifact(run_dir, reference):
    path = d.contained(run_dir / reference['uri'], run_dir)
    if 'sha256:' + d.sha(path) != reference['sha256']:
        raise RuntimeError('Evaluation artifact checksum differs')
    return d.load(path)


def audit_epoch(data):
    from migration.bootstrap_shared import audit_epoch as audit
    return audit(HERE, d.ROOT, data)


def transition(event):
    if event.event_type == 'IterationStarted' and event.payload.get('iteration', -1) < 19:
        raise RuntimeError('Completed imported batches cannot restart')
    if event.event_type in ('IterationStarted', 'IterationCompleted'):
        free = shutil.disk_usage(HERE).free
        with (HERE / 'resource_usage.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(at=d.now(), event=event.event_type,
                iteration=event.payload.get('iteration'), disk_free_bytes=free)) + '\n')
        if free < 8 * 1024**3:
            raise RuntimeError('Less than8GiB free disk; stop before exhausting project storage')


def run(resume=False):
    import fcntl
    d.arm_deadline()
    settings = runtime()
    from lrp_editing.editor_policy import require_current_editor
    require_current_editor(settings.editing.editor)
    d.readiness()
    data = data_protocol()
    from lrp_editing.evolution.settings import validate_prepared
    manifest = validate_prepared(settings)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / '.run.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (HERE / 'completed.json').exists():
            return validate_completion()
        if (RESULTS / 'events.jsonl').exists() and not resume:
            raise RuntimeError('Existing optimization requires explicit --resume')
        from migration.bootstrap_shared import verify_import
        verify_import(HERE, d.ROOT)
        from lrp_editing.evolution.provider import AstraProvider
        from lrp_editing.evolution.comparison import compare_test, summarize
        from lrp_editing.weights import tensor_hash
        host = host_setup(settings, manifest, RESULTS, transition_hook=transition)
        base_hashes = {name: tensor_hash(parameter) for name, parameter in host.weights.parameters.items()}
        frozen(RESULTS / 'base_parameter_hashes.json', base_hashes)
        engine = host.build_engine(AstraProvider(host))
        result = engine.run()
        if result.iterations != NEW_ITERATIONS:
            raise RuntimeError('Optimization did not complete all remaining71 iterations')
        coverage = audit_epoch(data)
        d.atomic(RESULTS / 'lrp_coverage.json', coverage)
        host.space.checkout(result.selected_candidate_id)
        changed = [name for name, parameter in host.weights.parameters.items() if tensor_hash(parameter) != base_hashes[name]]
        outside = [name for name in changed if not re.search(r'\.layers\.(12|13|14)\.', name)]
        if outside:
            raise RuntimeError('Selected checkpoint edited weights outside middle3')
        d.atomic(RESULTS / 'weight_audit.json', dict(complete=True, allowed_layers=LAYERS,
            changed_weights=changed, outside_allowed_layers=outside))
        checkpoint = host.space.export_selected(result.selected_candidate_id)
        compare_test(host, result, engine.scenario.test_cases)
        summary = dict(complete=True, selected_candidate_id=result.selected_candidate_id,
            original_candidate_id=host.seed_id, iterations=NEW_ITERATIONS, inherited_batches=BATCH_OFFSET, total_batches=72, epochs=1, counts=data['counts'],
            test_used_for_selection=False, splits={})
        for split in ('train', 'development', 'test'):
            before = endpoint(host, split, 'original', host.seed_id,
                supplied=d.load(RESULTS / 'comparison/before.json') if split == 'test' else None)
            after = endpoint(host, split, 'selected', result.selected_candidate_id,
                supplied=d.load(RESULTS / 'comparison/after.json') if split == 'test' else None)
            summary['splits'][split] = summarize(before, after)
            if summary['splits'][split].get('complete') is not True:
                raise RuntimeError(f'Final {split} evaluation is incomplete')
        d.atomic(RESULTS / 'final_summary.json', summary)
        lines = ['# Qwen3-1.7B middle3, one epoch', '',
            '190 TRAIN /189 DEV /162 fixed TEST;72 homogeneous mini-batches (20 preserved at the shared-model cutover,52 resumed).',
            'Inner editing, generation and AttnLRP share a resident Transformers model; official mini-batch, DEV and TEST evaluation uses vLLM.',
            'LRP retains all model stages with middle3 prebuild and exact lazy outer transitions.',
            'Fully passing batches skip editing and LRP after verified scoring.',
            'Acceptance requires mini-batch strict net gain followed by strict DEV gain over the accepted incumbent. There is no full-TRAIN gate.',
            'The selected checkpoint is chosen only by development performance. Test stays outside editing.', '',
            '| Split | Original strict prompt | Selected strict prompt | Change (pp) |',
            '|---|---:|---:|---:|']
        for split, value in summary['splits'].items():
            lines.append(f"| {split} | {value['before']['strict_prompt_accuracy']:.2%} | "
                f"{value['after']['strict_prompt_accuracy']:.2%} | "
                f"{value['deltas']['strict_prompt_accuracy']['percentage_points']:+.2f} |")
        lines += ['', 'TRAIN was exposed during editing; DEV selected the checkpoint.',
                  "TEST is held out from this run's optimization; this is the reused historical comparison set, not a new blind test.",
                  'Completed history, accepted checkpoints and the existing DEV incumbent were imported with original timestamps and checksums. Unfinished batch21 restarted under the shared model protocol.',
                  'Final TRAIN/DEV original outputs reuse the historical Transformers baseline; official edited outputs use vLLM. The archived unchanged-model DEV comparison differs by one strict case, so small differences can include backend effects.',
                  'Official automatic checks do not establish semantic answer quality.', '']
        (RESULTS / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
        validate_prepared(settings)
        d.readiness()
        files = ['events.jsonl', 'result.json', 'selected_checkpoint.json', 'final_summary.json', 'report.md',
                 'base_parameter_hashes.json', 'weight_audit.json', 'lrp_coverage.json']
        files += [f'final_evaluation/{split}/{label}.json' for split in data['fixed_splits']
                  for label in ('original', 'selected')]
        checkpoint_path = Path(checkpoint['checkpoint']).resolve()
        for name in ('manifest.json', 'weights.safetensors'):
            files.append(str(d.contained(checkpoint_path / name, RESULTS).relative_to(RESULTS)))
        marker = dict(complete=True, completed_at=d.now(), iterations=NEW_ITERATIONS, inherited_batches=BATCH_OFFSET, total_batches=72, epochs=1,
            selected_candidate_id=result.selected_candidate_id, counts=data['counts'],
            readiness_sha256=d.sha(HERE / 'readiness.json'),
            artifact_sha256={name: d.sha(RESULTS / name) for name in files})
        d.atomic(HERE / 'completed.json', marker)
        return validate_completion()


def validate_completion():
    value = d.load(HERE / 'completed.json')
    if value.get('complete') is not True or value.get('iterations') != NEW_ITERATIONS or value.get('epochs') != 1:
        raise RuntimeError('No verified complete one-epoch result')
    if value['readiness_sha256'] != d.readiness():
        raise RuntimeError('Completion belongs to changed readiness')
    d.verify_files(RESULTS, value['artifact_sha256'])
    data = data_protocol()
    coverage = audit_epoch(data)
    summary = d.load(RESULTS / 'final_summary.json')
    selected = d.load(RESULTS / 'selected_checkpoint.json')
    if selected['candidate_id'] != value['selected_candidate_id'] or summary['selected_candidate_id'] != value['selected_candidate_id']:
        raise RuntimeError('Selected checkpoint identity mismatch')
    for split, ids in data['fixed_splits'].items():
        for label, candidate in [('original', summary['original_candidate_id']), ('selected', value['selected_candidate_id'])]:
            validate_endpoint(d.load(RESULTS / f'final_evaluation/{split}/{label}.json'), candidate, ids)
        if not summary['splits'][split]['complete']:
            raise RuntimeError('Incomplete final endpoint')
    return dict(complete=True, iterations=NEW_ITERATIONS, inherited_batches=BATCH_OFFSET, total_batches=72, epochs=1, counts=value['counts'],
        selected_candidate_id=value['selected_candidate_id'], lrp_cases=coverage['cases'],
        final_summary=str(RESULTS / 'final_summary.json'), report=str(RESULTS / 'report.md'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'smoke', 'freeze', 'run', 'validate'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    functions = dict(prepare=prepare, smoke=smoke, freeze=freeze_readiness, validate=validate_completion)
    value = run(args.resume) if args.action == 'run' else functions[args.action]()
    print(json.dumps(value, indent=4), flush=True)


if __name__ == '__main__':
    main()
