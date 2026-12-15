"""CPU checks for preserving a completed prefix at a backend cutover."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def bootstrap(test):
    path = HERE / 'migration/bootstrap_shared.py'
    test.assertTrue(path.is_file(), 'Completed-prefix migration is not implemented')
    spec = importlib.util.spec_from_file_location('bootstrap_shared_test', path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def event(sequence, kind, iteration=None):
    return dict(sequence=sequence, event_type=kind, run_id='epoch1',
                timestamp=f'2026-12-08T00:00:{sequence:02d}+00:00',
                operation_id=f'epoch1:{sequence}',
                payload={} if iteration is None else {'iteration': iteration})


def history():
    return [event(1, 'RunStarted'), event(2, 'IterationStarted', 0),
            event(3, 'IterationCompleted', 0), event(4, 'ExtensionStateChanged'),
            event(5, 'DeferredWorkCompleted'), event(6, 'IterationStarted', 1),
            event(7, 'SessionStarted', 1)]


class CompletedPrefixTests(unittest.TestCase):
    def test_keeps_completed_reflection_and_excludes_unfinished_batch(self):
        value = bootstrap(self)
        prefix, pending = value.completed_prefix(history())
        self.assertEqual(pending, 1)
        self.assertEqual([row['sequence'] for row in prefix], [1, 2, 3, 4, 5])
        self.assertEqual(prefix[-1]['timestamp'], '2026-12-08T00:00:05+00:00')

    def test_refuses_a_gap_in_the_completed_history(self):
        value = bootstrap(self)
        rows = history()
        rows[1]['payload']['iteration'] = 1
        rows[2]['payload']['iteration'] = 1
        rows[5]['payload']['iteration'] = 2
        with self.assertRaisesRegex(RuntimeError, 'contiguous'):
            value.completed_prefix(rows)

    def test_byte_prefix_check_rejects_rewritten_history_but_allows_new_events(self):
        value = bootstrap(self)
        raw = b'{"sequence":1,"timestamp":"original"}\n'
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'events.jsonl'
            path.write_bytes(raw + b'{"sequence":2}\n')
            value.verify_event_prefix(path, raw)
            path.write_bytes(raw.replace(b'original', b'modified') + b'{"sequence":2}\n')
            with self.assertRaisesRegex(RuntimeError, 'prefix'):
                value.verify_event_prefix(path, raw)

    def test_artifact_reference_cannot_escape_the_source_run(self):
        value = bootstrap(self)
        valid = {'nested': [{'uri': 'sessions/abc/request.json', 'kind': 'session-request',
                             'sha256': 'sha256:' + 'a' * 64, 'bytes': 12}]}
        self.assertEqual(list(value.artifact_references(valid)), ['sessions/abc/request.json'])
        bad = copy.deepcopy(valid)
        bad['nested'][0]['uri'] = '../other-run/secret.json'
        with self.assertRaisesRegex(RuntimeError, 'relative'):
            value.artifact_references(bad)


class SharedMeasurementTests(unittest.TestCase):
    def test_search_tokens_are_verified_separately_from_official_tokens(self):
        import continuation
        self.assertTrue(hasattr(continuation, 'measurement_rows'),
                        'Shared search-baseline evidence is not verified')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            official = {'case_id': 'a', 'case_fingerprint': 'fixed-input',
                        'generation': {'token_ids': [1], 'provenance': {'backend': 'vllm'}},
                        'score': {'strict_prompt': False}}
            search = copy.deepcopy(official)
            search['generation'] = {'token_ids': [2], 'provenance': {'backend': 'transformers'}}
            def save(name, value):
                path = root / name
                path.write_text(json.dumps(value), encoding='utf-8')
                return {'uri': name, 'sha256': 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest(),
                        'bytes': path.stat().st_size, 'kind': 'fixture'}
            evaluation = {'candidate_id': 'candidate', 'observations': [
                {'case_id': 'a', 'output': save('official.json', official), 'score': 0, 'disposition': 'success'}]}
            baseline = {'candidate_id': 'candidate', 'records': [search], 'official_records': [official],
                        'route': 'transformers'}
            receipt = {'protocol': 'shared-tf-lrp/v1', 'status': 'measured',
                'candidate_id': 'candidate', 'search_backend': 'transformers',
                'search_baseline': save('baseline.json', baseline),
                'official_cases': [{'case_id': 'a', 'strict_prompt': False,
                    'generated_token_ids_sha256': hashlib.sha256(json.dumps([1]).encode()).hexdigest()}]}
            self.assertEqual(continuation.measurement_rows(root, receipt, evaluation), [search])
            baseline['route'] = 'vllm'
            receipt['search_baseline'] = save('baseline.json', baseline)
            with self.assertRaisesRegex(RuntimeError, 'route'):
                continuation.measurement_rows(root, receipt, evaluation)
            baseline['route'] = 'transformers'
            receipt['search_baseline'] = save('baseline.json', baseline)
            receipt['official_cases'][0]['generated_token_ids_sha256'] = hashlib.sha256(json.dumps([2]).encode()).hexdigest()
            with self.assertRaisesRegex(RuntimeError, 'official'):
                continuation.measurement_rows(root, receipt, evaluation)


@unittest.skipUnless(os.name == 'posix', 'Deployed Linux environment isolation')
class ImportIsolationTests(unittest.TestCase):
    def test_module_subprocess_ignores_shadow_sources_in_its_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shadow, trusted = root / 'shadow', root / 'trusted'
            shadow.mkdir()
            trusted.mkdir()
            (shadow / 'detached.py').write_text("raise RuntimeError('untrusted cwd selected')\n")
            (trusted / 'import_origin_probe.py').write_text(
                "import json, detached, lrp_editing\n"
                "from external.debug_xai import adapter\n"
                "print(json.dumps([detached.__file__,lrp_editing.__file__,adapter.__file__]))\n")
            command = ('source ' + shlex.quote(str(HERE / 'run_env.sh'))
                + '; export PYTHONPATH="$PYTHONPATH:' + str(trusted) + '"; cd '
                + shlex.quote(str(shadow)) + '; exec ' + shlex.quote(sys.executable)
                + ' -B -m import_origin_probe')
            environment = dict(os.environ)
            environment.pop('PYTHONSAFEPATH', None)
            result = subprocess.run(['/bin/bash', '-c', command],
                cwd='/data/rongyuan/lrp_model_editing', env=environment,
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            origins = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertTrue(all(Path(path).resolve().is_relative_to(HERE) for path in origins), origins)


if __name__ == '__main__':
    unittest.main()
