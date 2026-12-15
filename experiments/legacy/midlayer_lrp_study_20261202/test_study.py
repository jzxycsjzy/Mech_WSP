import hashlib
import json
from pathlib import Path
import unittest

import study


class StudyProtocolTests(unittest.TestCase):
    def test_explicit_every_case_online_protocol(self):
        settings=study.online_config()
        self.assertTrue(settings['all_cases'])
        self.assertTrue(settings['fresh_edited_objectives'])
        self.assertEqual(settings['vote_provider'],'copilot_sdk')
        self.assertNotIn('cloudgpt_module',settings)

    def test_exact_frozen_data_and_batch_coverage(self):
        frozen = study.load_frozen()
        self.assertEqual(frozen['dataset_sha256'], hashlib.sha256(study.DATA.read_bytes()).hexdigest())
        self.assertEqual([len(frozen['splits'][s]) for s in ('train','development','test')], [21,14,162])
        self.assertEqual([i for b in frozen['batches'] for i in b['ids']], frozen['splits']['train'])
        study.validate_frozen(frozen)

    def test_reject_cross_split_leakage_and_mixed_batches(self):
        frozen = study.load_frozen()
        frozen['splits']['development'][0] = frozen['splits']['train'][0]
        with self.assertRaises(ValueError):
            study.validate_frozen(frozen)
        frozen = study.load_frozen()
        frozen['batches'][0]['ids'][0] = frozen['batches'][1]['ids'][0]
        with self.assertRaises(ValueError):
            study.validate_frozen(frozen)

    def test_five_fixed_regions_and_equal_legacy_budgets(self):
        self.assertEqual(study.ARMS, {
            'all': list(range(28)), 'middle50': list(range(7,21)),
            'middle_third': list(range(9,18)), 'middle3': [12,13,14], 'late3': [25,26,27]})
        frozen = study.load_frozen()
        for arm, layers in study.ARMS.items():
            c = study.editing_config(arm, frozen)
            self.assertEqual(c['weights']['allowed_layers'], layers)
            self.assertEqual(c['editor']['max_forward_passes'], 50)
            self.assertEqual(c['editor']['max_tool_calls'], 300)
            self.assertEqual(c['editor']['max_rounds'], 200)
            self.assertEqual(c['editor']['max_cases_per_pass'], 3)
            self.assertEqual(c['editor']['reasoning_effort'], 'xhigh')
            self.assertEqual(c['generation'], frozen['settings']['editing']['generation'])
            self.assertEqual(c['data']['edit_case_ids'], frozen['splits']['train'])
            self.assertTrue(c['editor']['numeric_python'].endswith('/.venv/bin/python'))
            for value in (c['output_root'], c['data']['path'], c['model']['name_or_path'],
                          c['editor']['numeric_python'], c['model']['cache_dir']):
                self.assertTrue(value.startswith(study.REMOTE_ROOT + '/'))

    def test_unknown_arm_is_rejected(self):
        with self.assertRaises(ValueError):
            study.editing_config('typo', study.load_frozen())


if __name__ == '__main__':
    unittest.main()
