"""Verified continuation of completed batches across the backend cutover."""
import hashlib
import json
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_graph_artifacts(path, expected_candidate_id, accelerated=True, *,
                             expected_sha256=None, run_dir=None):
    """Audit an immutable worker bundle, including every dense matrix and replay input.

    New middle-three graphs require their sealed candidate/reconstruction recipe;
    inherited graphs must retain the original full 28-transition coverage.
    No model or weight-loading dependency is imported by this audit.
    """
    from external.debug_xai.graph_storage import transition_coverage, validate_dense_graph
    from external.debug_xai.lazy_graph import digest, load_reconstruction_recipe

    path = Path(path).resolve()
    directory = path.parent
    if path.name != 'attribution_graph.json' or (
        run_dir is not None and not path.is_relative_to(Path(run_dir).resolve())
    ):
        raise RuntimeError('LRP graph path escapes its run or is not a worker graph')
    try:
        manifest_path = (directory / 'manifest.json').resolve()
        if not manifest_path.is_relative_to(directory):
            raise RuntimeError('LRP manifest path escapes the graph directory')
        manifest = load(manifest_path)
        if (manifest.get('schema') != 'debug-xai.run.v1'
                or manifest.get('status') != 'complete'
                or manifest.get('finite_values') is not True):
            raise RuntimeError('LRP worker manifest does not declare a complete finite graph')
        files = manifest['files']
        required = {'attribution_graph.json', 'request.json', 'input_attribution.json'}
        if accelerated:
            required |= {'candidate.json', 'reconstruction.json'}
        if not isinstance(files, dict) or not required <= files.keys():
            raise RuntimeError('LRP manifest is missing required graph, candidate, or recipe artifacts')
        verified = {}
        for name, info in files.items():
            artifact = (directory / name).resolve()
            if not artifact.is_relative_to(directory) or not artifact.is_file():
                raise RuntimeError('LRP manifest artifact path escapes the graph directory or is missing')
            actual = sha(artifact)
            if (actual != info['sha256']
                    or ('bytes' in info and artifact.stat().st_size != info['bytes'])):
                raise RuntimeError(f'LRP artifact checksum or size differs: {name}')
            verified[str(artifact)] = actual
        if expected_sha256 is not None and verified[str(path)] != expected_sha256:
            raise RuntimeError('LRP graph checksum differs from its measurement receipt')
        graph = load(path)
        validate_dense_graph(graph)
        meta = graph['metadata']
        if meta['current_parent']['candidate_id'] != expected_candidate_id:
            raise RuntimeError('LRP graph belongs to another candidate')
        stages = [{'layer': -1, 'site': 'embedding', 'id': 'embedding'}] + [
            {'layer': layer, 'site': 'post', 'id': f'L{layer}.post'} for layer in range(28)
        ]
        if meta['granularity'] != 'block' or meta['stages'] != stages:
            raise RuntimeError('LRP graph must retain all 29 Qwen3-1.7B block stages')
        expected_coverage = transition_coverage(
            stages, [12, 13, 14] if accelerated else None, meta['num_tokens']
        )
        coverage = meta.get('transition_coverage')
        if accelerated:
            if coverage != expected_coverage:
                raise RuntimeError('Accelerated graph must have exact initial middle-three transition coverage')
        elif coverage is not None and coverage != expected_coverage:
            raise RuntimeError('Inherited graph must have full transition coverage')
        for transition in graph['transitions']:
            info = files.get(transition['file'])
            if info is None or transition['sha256'] != info['sha256']:
                raise RuntimeError('Graph archive checksum differs from its worker manifest')
        if accelerated:
            components = load(directory / 'candidate.json')
            if not isinstance(components, dict) or 'sha256:' + digest(components) != expected_candidate_id:
                raise RuntimeError('Candidate snapshot checksum differs from the graph candidate identity')
            overlays = {name: value for name, value in components.items()
                        if name != '__base_fingerprint__' and value != 'base'}
            if (components.get('__base_fingerprint__') != meta['current_parent']['base_fingerprint']
                    or overlays != meta['current_parent']['overlays']):
                raise RuntimeError('Candidate snapshot base or overlays differ from graph identity')
            recipe = load_reconstruction_recipe(directory, meta)
            if recipe['request'].get('transition_layers') != [12, 13, 14]:
                raise RuntimeError('Reconstruction recipe does not preserve initial middle-three scope')
        verified[str(manifest_path)] = sha(manifest_path)
        return verified
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f'Invalid LRP graph artifact bundle: {exc}') from exc


def source_state(here, project_root, offset=1):
    receipt = load(here / 'migration/pause_receipt.json')
    source = Path(receipt['source']).resolve()
    if not source.is_relative_to(project_root.resolve()) or source == here.resolve():
        raise RuntimeError('Migration source escapes approved project')
    event_name = 'results/epoch1/events.jsonl'
    saved = here / 'migration' / event_name
    if (not receipt.get('paused') or receipt.get('remaining_processes')
            or not 0 < offset <= receipt.get('completed_iterations', 0)
            or sha(saved) != receipt['files'][event_name]['sha256']
            or sha(source / event_name) != sha(saved)):
        raise RuntimeError('Migration progress snapshot differs')
    events = [json.loads(line) for line in saved.read_text().splitlines()]
    done = [e['payload'] for e in events if e['event_type'] == 'IterationCompleted']
    if (len(done) != receipt['completed_iterations']
            or [e['iteration'] for e in done] != list(range(receipt['completed_iterations']))
            or any(e.get('accepted') for e in done)
            or any(e['event_type'] in ('EvolutionRecorded', 'CandidateFinalized') for e in events)
            or len({e['resulting_candidate_id'] for e in done}) != 1):
        raise RuntimeError('This continuation requires unchanged seed after completed prefix')
    return source / 'results/epoch1', events, receipt


def measurement_rows(run_dir, receipt, evaluation):
    """Keep the official gate evidence distinct from the actual search/LRP tokens."""
    root = Path(run_dir).resolve()
    def artifact(reference):
        path = (root / reference['uri']).resolve()
        if (not path.is_relative_to(root) or 'sha256:' + sha(path) != reference['sha256']
                or ('bytes' in reference and path.stat().st_size != reference['bytes'])):
            raise RuntimeError('Measurement artifact checksum or location differs')
        return load(path)
    official = [artifact(obs['output']) for obs in evaluation['observations']]
    if receipt.get('protocol') != 'shared-tf-lrp/v1' or receipt.get('status') == 'skipped_all_passed':
        return official
    if receipt.get('status') != 'measured':
        raise RuntimeError('Shared mixed batch never completed search-baseline LRP')
    expected = [dict(case_id=row['case_id'], strict_prompt=row['score']['strict_prompt'],
        generated_token_ids_sha256=hashlib.sha256(json.dumps(row['generation']['token_ids']).encode()).hexdigest())
        for row in official]
    if receipt.get('official_cases') != expected:
        raise RuntimeError('Shared measurement official evidence differs from the formal gate')
    if type(receipt['search_baseline'].get('bytes')) is not int:
        raise RuntimeError('Shared search baseline requires a complete artifact reference')
    baseline = artifact(receipt['search_baseline'])
    records = baseline['records']
    if (baseline['candidate_id'] != receipt['candidate_id']
            or baseline['candidate_id'] != evaluation['candidate_id']
            or baseline['official_records'] != official
            or [row['case_id'] for row in records] != [row['case_id'] for row in official]
            or any(row['case_fingerprint'] != old['case_fingerprint']
                   for row, old in zip(records, official, strict=True))):
        raise RuntimeError('Shared search baseline candidate or ordered input differs')
    backend = receipt.get('search_backend')
    if baseline.get('route') != backend:
        raise RuntimeError('Shared search baseline route differs from the measurement')
    if backend not in ('transformers', 'vllm') or any(
        row['generation'].get('provenance', {}).get('backend') != backend for row in records
    ):
        raise RuntimeError('Shared search baseline backend provenance differs')
    return records


def audit_segment(run_dir, events, plan, *, completed_count, global_offset=0, accelerated=False,
                  start_iteration=0):
    completed = [e['payload']['iteration'] for e in events if e['event_type'] == 'IterationCompleted'
                 and start_iteration <= e['payload']['iteration'] < completed_count]
    if completed != list(range(start_iteration, completed_count)):
        raise RuntimeError('Completed iteration prefix differs')
    sampled = [e for e in events if e['event_type'] == 'BatchSampled'
               and start_iteration <= e['payload']['iteration'] < completed_count]
    if len(sampled) != completed_count - start_iteration:
        raise RuntimeError('Batch sampling coverage differs')
    for index, event in enumerate(sampled):
        if event['payload']['iteration'] != index + start_iteration or event['payload']['case_ids'] != plan[index]:
            raise RuntimeError('Batch sampling differs from frozen plan')
    evaluations = {e['payload']['evaluation']['iteration']: e for e in events
                   if e['event_type'] == 'EvaluationCompleted'
                   and e['payload']['evaluation']['purpose'] == 'train_before'
                   and e['payload']['evaluation']['split'] == 'train'}
    receipts = [p for p in sorted((run_dir / 'lrp_measurements').glob('*.json'))
                if start_iteration <= load(p)['iteration'] < completed_count]
    if (len(receipts) != completed_count - start_iteration
            or {load(p)['iteration'] for p in receipts} != set(range(start_iteration, completed_count))):
        raise RuntimeError('Require a measured or all-passed receipt for each batch')
    result = {'case_ids': [], 'graphs': {}, 'graph_artifacts': {}, 'receipts': {},
              'skipped_batches': [], 'measured_cases': 0}
    for path in receipts:
        receipt = load(path)
        index = receipt['iteration']
        event = evaluations[index]
        evaluation = event['payload']['evaluation']
        observations = evaluation['observations']
        if (receipt['candidate_id'] != evaluation['candidate_id']
                or receipt['operation_id'] != event['operation_id']
                or [r['case_id'] for r in receipt['cases']] != plan[index - start_iteration]
                or [r['case_id'] for r in observations] != plan[index - start_iteration]):
            raise RuntimeError('Attribution receipt candidate/case identity differs')
        skipped = receipt.get('status') == 'skipped_all_passed'
        if skipped:
            result['skipped_batches'].append(global_offset + index)
        records = measurement_rows(run_dir, receipt, evaluation)
        for row, obs, output in zip(receipt['cases'], observations, records, strict=True):
            token_sha = hashlib.sha256(json.dumps(output['generation']['token_ids']).encode()).hexdigest()
            if (token_sha != row['generated_token_ids_sha256']
                    or output['score']['strict_prompt'] != row['strict_prompt']):
                raise RuntimeError('Receipt differs from actual generated evidence')
            if skipped:
                if (output['score']['strict_prompt'] is not True or obs.get('score') != 1
                        or obs.get('disposition') != 'success' or row.get('graph_file')):
                    raise RuntimeError('Only fully passing batches may skip LRP')
            else:
                graph_path = Path(row['graph_file']).resolve()
                artifacts = validate_graph_artifacts(
                    graph_path, receipt['candidate_id'], accelerated,
                    expected_sha256=row['graph_sha256'], run_dir=run_dir,
                )
                result['graph_artifacts'].update(artifacts)
                result['graphs'][str(graph_path)] = row['graph_sha256']
                result['measured_cases'] += 1
            result['case_ids'].append(row['case_id'])
        result['receipts'][str(path)] = sha(path)
    return result


def audit(here, project_root, data, offset=1):
    old, old_events, _ = source_state(here, project_root, offset)
    new = here / 'results/epoch1'
    new_events = [json.loads(line) for line in (new / 'events.jsonl').read_text().splitlines()]
    plan = data['training_batches']
    before = audit_segment(old, old_events, plan[:offset], completed_count=offset)
    after = audit_segment(new, new_events, plan[offset:], completed_count=len(plan)-offset,
                          global_offset=offset, accelerated=True)
    if Counter(before['case_ids'] + after['case_ids']) != Counter(data['fixed_splits']['train']):
        raise RuntimeError('Combined continuation did not cover all training cases exactly once')
    return dict(complete=True, batches=len(plan), inherited_batches=offset,
                new_batches=len(plan)-offset, cases=len(before['case_ids'])+len(after['case_ids']),
                measured_cases=before['measured_cases']+after['measured_cases'],
                skipped_all_passed_batches=before['skipped_batches']+after['skipped_batches'],
                graph_sha256=before['graphs'] | after['graphs'],
                graph_artifact_sha256=before['graph_artifacts'] | after['graph_artifacts'],
                receipt_sha256=before['receipts'] | after['receipts'])
