"""CPU-only checks of endpoint identity and frozen continuation contracts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import hashlib
import importlib.util

import warm_start
import study


def record(case_id='a'):
    return {'case_id': case_id, 'case_fingerprint': 'fixture',
            'generation': {'case_id': case_id, 'response': 'PASS', 'raw_response': 'PASS',
                           'token_ids': [11, 12], 'finish_reason': 'eos',
                           'generated_tokens': 2, 'reasoning': ''},
            'score': {'strict_prompt': True, 'loose_prompt': True,
                      'strict_instructions': [True], 'loose_instructions': [True]}}


class EndpointTests(unittest.TestCase):
    def test_in_memory_tuples_match_json_arrays_without_changing_values_or_inputs(self):
        expected, actual = [record()], [record()]
        actual[0]['generation']['token_ids'] = (11, 12)
        actual[0]['score']['strict_instructions'] = (True,)
        actual[0]['score']['loose_instructions'] = (True,)
        result = warm_start.compare_endpoint_records(expected, actual, ['a'])
        self.assertTrue(result['complete'])
        self.assertEqual(actual[0]['generation']['token_ids'], (11, 12))
        actual[0]['generation']['token_ids'] = (11, 13)
        with self.assertRaisesRegex(RuntimeError, 'generation'):
            warm_start.compare_endpoint_records(expected, actual, ['a'])
        actual[0]['generation']['token_ids'] = (11, 12)
        actual[0]['score']['strict_instructions'] = (False,)
        with self.assertRaisesRegex(RuntimeError, 'score'):
            warm_start.compare_endpoint_records(expected, actual, ['a'])

    def test_accepts_exact_tokens_scores_and_order(self):
        rows = [record('a'), record('b')]
        self.assertEqual(warm_start.compare_endpoint_records(rows, copy.deepcopy(rows), ['a', 'b']),
                         {'complete': True, 'cases': 2, 'case_ids': ['a', 'b'],
                          'tokens_equal': True, 'scores_equal': True})

    def test_rejects_token_difference_even_when_text_and_score_match(self):
        expected, actual = [record()], [record()]
        actual[0]['generation']['token_ids'] = [11, 13]
        with self.assertRaisesRegex(RuntimeError, 'generation'):
            warm_start.compare_endpoint_records(expected, actual, ['a'])

    def test_rejects_changed_score_missing_tokens_and_inference_error(self):
        for field in ('score', 'token_ids', 'error'):
            with self.subTest(field=field):
                actual = [record()]
                if field == 'score':
                    actual[0]['score']['strict_prompt'] = False
                elif field == 'token_ids':
                    actual[0]['generation']['token_ids'] = None
                else:
                    actual = [{'case_id': 'a', 'error': 'generation failed'}]
                with self.assertRaises(RuntimeError):
                    warm_start.compare_endpoint_records([record()], actual, ['a'])

    def test_rejects_reordered_and_duplicate_cases(self):
        for rows in ([record('b'), record('a')], [record('a'), record('a')]):
            with self.assertRaisesRegex(RuntimeError, 'coverage'):
                warm_start.compare_endpoint_records([record('a'), record('b')], rows, ['a', 'b'])


class FrozenConfigTests(unittest.TestCase):
    def test_only_output_and_dataset_location_change_from_each_e1_config(self):
        for mode, directory in [('online_lrp', 'midlayer_lrp_study_20261202'),
                                ('no_lrp', 'midlayer_study_20261202')]:
            path = Path(__file__).parent.parent / directory / 'study.py'
            spec = importlib.util.spec_from_file_location('fixture_' + mode, path)
            legacy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(legacy)
            for arm in legacy.ARMS:
                original = legacy.editing_config(arm, legacy.load_frozen())
                actual = study.editing_config(mode, arm)
                want = copy.deepcopy(original)
                want['output_root'] = '/data/rongyuan/lrp_model_editing/runs/midlayer_epoch2_20261204/' + mode + '/arms/' + arm
                want['data']['path'] = '/data/rongyuan/lrp_model_editing/runs/midlayer_epoch2_20261204/pilot.jsonl'
                self.assertEqual(actual, want)


def epoch_events(seed='E1'):
    batches = [{'ids': [str(3 * i + j) for j in range(3)], 'tag': 't'} for i in range(7)]
    events = [{'event_type': 'RunStarted', 'payload': {'seed_candidate': {'candidate_id': seed, 'parent_ids': []}}}]
    for i, batch in enumerate(batches):
        events += [{'event_type': 'BatchSampled', 'payload': {'iteration': i, 'case_ids': batch['ids']}},
                   {'event_type': 'IterationCompleted', 'payload': {'iteration': i}}]
    events += [{'event_type': 'RunCompleted', 'payload': {'iterations': 7}}]
    return batches, events


class EpochAuditTests(unittest.TestCase):
    def test_existing_epoch_requires_explicit_resume_and_own_e1_seed(self):
        _, events = epoch_events()
        study.require_resume([], False, 'E1')
        study.require_resume(events, True, 'E1')
        with self.assertRaises(RuntimeError):
            study.require_resume(events, False, 'E1')
        with self.assertRaises(RuntimeError):
            study.require_resume(events, True, 'another-condition')

    def test_endpoint_eval_loads_only_matching_candidate_with_verified_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'a.json'
            output.write_text(json.dumps(record()))
            reference = {'uri': 'a.json', 'sha256': 'sha256:' + hashlib.sha256(output.read_bytes()).hexdigest()}
            evaluation = {'candidate_id': 'E1', 'split': 'development', 'requested_case_ids': ['a'],
                          'observations': [{'case_id': 'a', 'candidate_id': 'E1', 'score': 1.0,
                                            'output': reference}]}
            events = [{'event_type': 'EvaluationCompleted', 'payload': {'evaluation': evaluation}}]
            self.assertEqual(study.evaluation_records(root, events, 'E1', 'development', ['a']), [record()])
            with self.assertRaises(RuntimeError):
                study.evaluation_records(root, events, 'original', 'development', ['a'])
            output.write_text(json.dumps(record('tampered')))
            with self.assertRaises(RuntimeError):
                study.evaluation_records(root, events, 'E1', 'development', ['a'])

    def test_one_e1_root_and_exact_seven_batches_are_required(self):
        batches, events = epoch_events()
        self.assertEqual(study.validate_epoch_events(events, batches, 'E1'),
                         {'complete': True, 'iterations': 7, 'seed_candidate_id': 'E1'})
        with self.assertRaises(RuntimeError):
            study.validate_epoch_events(events, batches, 'original')
        for changed in (events[:-2] + events[-1:], events + [events[1]]):
            with self.assertRaises(RuntimeError):
                study.validate_epoch_events(changed, batches, 'E1')
        events[1]['payload']['case_ids'] = list(reversed(events[1]['payload']['case_ids']))
        with self.assertRaises(RuntimeError):
            study.validate_epoch_events(events, batches, 'E1')

    def test_lrp_requires_every_case_and_links_generation_and_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            batches, events = epoch_events()
            receipts = root / 'lrp_measurements'
            receipts.mkdir()
            for i, batch in enumerate(batches):
                observed, cases = [], []
                for case_id in batch['ids']:
                    row = record(case_id)
                    output = root / ('output-' + case_id + '.json')
                    output.write_text(json.dumps(row))
                    graph = root / ('graph-' + case_id + '.json')
                    graph.write_text(json.dumps({'metadata': {'current_parent': {'candidate_id': 'E1'}}}))
                    observed.append({'case_id': case_id, 'candidate_id': 'E1', 'output': {
                        'uri': output.name, 'sha256': 'sha256:' + hashlib.sha256(output.read_bytes()).hexdigest()}})
                    cases.append({'case_id': case_id, 'graph_file': str(graph),
                                  'graph_sha256': hashlib.sha256(graph.read_bytes()).hexdigest(),
                                  'strict_prompt': True,
                                  'generated_token_ids_sha256': hashlib.sha256(json.dumps([11, 12]).encode()).hexdigest()})
                operation = f'pilot:iteration:{i}:train-before'
                events.append({'event_type': 'EvaluationCompleted', 'operation_id': operation,
                               'payload': {'evaluation': {'split': 'train', 'purpose': 'train_before',
                                   'iteration': i, 'candidate_id': 'E1', 'observations': observed}}})
                (receipts / f'{i}.json').write_text(json.dumps({'iteration': i, 'operation_id': operation,
                                                              'candidate_id': 'E1', 'cases': cases}))
            result = study.audit_lrp_coverage(root, batches, events)
            self.assertIsNotNone(result)
            self.assertTrue(result['complete'])
            self.assertEqual(result['parent_cases'], 21)
            self.assertEqual(result['passing_cases'], 21)
            last = receipts / '6.json'
            value = json.loads(last.read_text())
            value['cases'][0]['generated_token_ids_sha256'] = '0' * 64
            last.write_text(json.dumps(value))
            with self.assertRaisesRegex(RuntimeError, 'generation'):
                study.audit_lrp_coverage(root, batches, events)
            last.unlink()
            with self.assertRaises(RuntimeError):
                study.audit_lrp_coverage(root, batches, events)


class CompletionTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).parent / 'test-scratch'
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'no_lrp/arms/all/pilot'
        batches, events = epoch_events()
        events[-1]['payload']['selected_candidate_id'] = 'E2'
        events += [{'event_type': 'OptimizationCompleted', 'payload': {'candidate_id': 'E2'}},
                   {'event_type': 'TestEvaluationCompleted', 'payload': {'evaluation': {'candidate_id': 'E2'}}}]
        self.protocol = {'batches': batches}
        self.seeds = {'conditions': {'no_lrp/all': {'candidate_id': 'E1'}}}
        study.write(self.root / 'protocol.json', self.protocol)
        study.write(self.root / 'seeds.json', self.seeds)
        self.checkpoint = self.run / 'runtime/checkpoints/selected-E2'
        study.write(self.checkpoint / 'manifest.json', {'base_fingerprint': study.EXPECTED_BASE})
        (self.checkpoint / 'weights.safetensors').write_bytes(b'tiny-checkpoint-fixture')
        selected = {'candidate_id': 'E2', 'checkpoint': str(self.checkpoint.resolve())}
        files = {'selected_checkpoint.json': selected, 'weight_audit.json': {'out_of_range_changed': 0},
                 'metrics-summary.json': {},
                 'endpoint_reproduction.json': {'complete': True}, 'training_comparison.json': {},
                 'comparison/original.json': [], 'comparison/epoch1.json': [], 'comparison/epoch2.json': [],
                 'comparison/three_way_summary.json': {'complete': True, 'test': {}, 'train': {}}}
        for name, value in files.items():
            study.write(self.run / name, value)
        study.write(self.run.parent / 'manifest.json', {'epoch': 2})
        (self.run / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))
        self.marker = dict(complete=True, status='completed', metrics_validated=True, mode='no_lrp', arm='all',
                           epoch=2, iterations=7, base_fingerprint=study.EXPECTED_BASE, seed_candidate_id='E1',
                           selected='E2', candidate_id='E2', checkpoint=str(self.checkpoint.resolve()),
                           manifest_sha256=study.sha(self.run.parent / 'manifest.json'),
                           protocol_sha256=study.sha(self.root / 'protocol.json'),
                           seeds_sha256=study.sha(self.root / 'seeds.json'), artifact_sha256={
                               p.relative_to(self.run).as_posix(): study.sha(p) for p in self.run.rglob('*') if p.is_file()})
        study.write(self.run / 'completed.json', self.marker)

    def tearDown(self):
        self.temporary.cleanup()

    def test_completed_marker_cannot_replace_missing_comparison_metrics(self):
        with self.assertRaisesRegex(RuntimeError, 'comparison'):
            study.validate_completion(self.root, 'no_lrp', 'all')

    def test_tampered_output_is_rejected(self):
        study.write(self.run / 'comparison/epoch2.json', [{'changed': True}])
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            study.validate_completion(self.root, 'no_lrp', 'all')

    def valid_fixture(self):
        train_ids = [case for batch in self.protocol['batches'] for case in batch['ids']]
        test_ids = [f't{i}' for i in range(162)]
        self.protocol['splits'] = {'train': train_ids, 'development': [f'd{i}' for i in range(14)], 'test': test_ids}
        study.write(self.root / 'protocol.json', self.protocol)
        candidates = {'original': 'BASE', 'epoch1': 'E1', 'epoch2': 'E2'}
        for label in candidates:
            study.write(self.run / 'comparison' / f'{label}.json', [record(i) for i in test_ids])
        study.write(self.run / 'training_comparison.json', {
            label: {'candidate_id': candidate, 'records': [record(i) for i in train_ids]}
            for label, candidate in candidates.items()})
        pairs = ['original_to_epoch1', 'epoch1_to_epoch2', 'original_to_epoch2']
        summary = {'complete': True, 'candidate_ids': candidates, 'test_used_for_optimization': False,
                   'test': {pair: {'complete': True, 'requested_cases': 162} for pair in pairs},
                   'train': {pair: {'complete': True, 'requested_cases': 21} for pair in pairs}}
        study.write(self.run / 'comparison/three_way_summary.json', summary)
        study.write(self.run / 'preflight/training.json', {'candidate_id': 'E1'})
        endpoint = {'complete': True, 'seed_candidate_id': 'E1', 'train': {'cases': 21},
                    'development': {'cases': 14}, 'artifact_sha256': {
                        'preflight/training.json': study.sha(self.run / 'preflight/training.json')}}
        study.write(self.run / 'endpoint_reproduction.json', endpoint)
        study.write(self.run / 'metrics-summary.json', {'cost': {}})
        study.write(self.run.parent / 'manifest.json', {'epoch': 2})
        study.write(self.checkpoint / 'manifest.json', {'base_fingerprint': study.EXPECTED_BASE,
                     'weights_sha256': study.sha(self.checkpoint / 'weights.safetensors')})
        self.marker.update(original_candidate_id='BASE', checkpoint=str(self.checkpoint.resolve()),
                           protocol_sha256=study.sha(self.root / 'protocol.json'),
                           manifest_sha256=study.sha(self.run.parent / 'manifest.json'))
        self.refresh_marker()

    def refresh_marker(self):
        self.marker['artifact_sha256'] = {
            p.relative_to(self.run).as_posix(): study.sha(p) for p in self.run.rglob('*')
            if p.is_file() and p.name != 'completed.json'}
        study.write(self.run / 'completed.json', self.marker)

    def test_complete_evidence_roundtrip_and_selection_disagreement(self):
        self.valid_fixture()
        self.assertEqual(study.validate_completion(self.root, 'no_lrp', 'all')['selected'], 'E2')
        events = study.events_at(self.run)
        events[-1]['payload']['evaluation']['candidate_id'] = 'another-candidate'
        (self.run / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))
        self.refresh_marker()
        with self.assertRaisesRegex(RuntimeError, 'disagree'):
            study.validate_completion(self.root, 'no_lrp', 'all')

    def test_missing_optimizer_usage_cannot_validate_as_completed(self):
        self.valid_fixture()
        (self.run / 'metrics-summary.json').unlink()
        self.refresh_marker()
        with self.assertRaisesRegex(RuntimeError, 'omits'):
            study.validate_completion(self.root, 'no_lrp', 'all')

    def test_changed_arm_manifest_is_detected(self):
        self.valid_fixture()
        study.write(self.run.parent / 'manifest.json', {'epoch': 99})
        with self.assertRaisesRegex(RuntimeError, 'manifest'):
            study.validate_completion(self.root, 'no_lrp', 'all')


if __name__ == '__main__':
    unittest.main()
