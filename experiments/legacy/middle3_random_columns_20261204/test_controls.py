"""CPU checks for transporting the observed edit to one fixed random mapping."""
import hashlib
import unittest
from unittest.mock import patch

import torch
import build_controls as b


class ControlsTests(unittest.TestCase):
    def setUp(self):
        self.base = torch.arange(48, dtype=torch.float32).reshape(6, 8) / 64
        self.columns = [1, 3, 7]
        # Non-rank-one, zeros and both signs rule out newly sampled r/k noise.
        displacement = torch.tensor([
            [.125, -.25, 0], [.5, 0, -.125], [0, .375, .25],
            [-.25, .125, -.5], [.0625, -.125, .375], [.25, .5, -.25],
        ], dtype=torch.float64)
        self.delta = torch.zeros_like(self.base, dtype=torch.float64)
        self.delta[:, self.columns] = displacement

    def expected_mapping(self, seed=123, name='L12'):
        material = f'middle3-random-columns/v1|column_permutation|{seed}|{name}'
        seed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], 'big') & ((1 << 63)-1)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        return torch.randperm(8, generator=generator)[:3].tolist()

    def test_exact_observed_values_rows_and_signs_move_in_draw_order(self):
        target, audit = b.random_target(self.base, self.delta, self.columns, 123, 'L12')
        destination = self.expected_mapping()
        self.assertEqual(audit.get('source_columns'), self.columns)
        self.assertEqual(audit.get('destination_columns'), destination)
        expected = self.base.clone()
        expected[:, destination] = (self.base[:, destination].double()
            + audit['scale'] * self.delta[:, self.columns]).float()
        self.assertTrue(torch.equal(target, expected))
        outside = sorted(set(range(8)) - set(destination))
        self.assertTrue(torch.equal(target[:, outside].view(torch.int32),
                                    self.base[:, outside].view(torch.int32)))
        self.assertEqual(audit['support_columns'], sorted(destination))
        self.assertEqual(audit['overlap_columns'], sorted(set(destination) & set(self.columns)))
        self.assertEqual(audit['overlap_count'], len(audit['overlap_columns']))
        self.assertEqual(audit.get('fixed_points'), sum(a == z for a, z in zip(self.columns, destination)))
        self.assertGreater(audit['scale'], 0)
        self.assertNotIn('r_sha256', audit)
        self.assertNotIn('k_sha256', audit)

    def test_mapping_is_drawn_once_and_not_changed_by_norm_calibration(self):
        with patch.object(torch, 'randperm', wraps=torch.randperm) as draw:
            _, audit = b.random_target(self.base, self.delta, self.columns, 123, 'L12')
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(audit['destination_columns'], self.expected_mapping())

    def test_failed_fp32_calibration_does_not_resample(self):
        huge = torch.full((6, 8), 1e30, dtype=torch.float32)
        with patch.object(torch, 'randperm', wraps=torch.randperm) as draw:
            with self.assertRaisesRegex(ValueError, 'do not resample'):
                b.random_target(huge, self.delta, self.columns, 123, 'L12')
        self.assertEqual(draw.call_count, 1)

    def test_effective_fp32_norm_and_rounding_residual_are_measured(self):
        base = self.base + torch.tensor(.1, dtype=torch.float32)
        delta = ((base.double()+self.delta/33).float().double()-base.double())
        target, audit = b.random_target(base, delta, self.columns, 123, 'L12')
        actual = target.double()-base.double()
        self.assertLessEqual(abs(float(actual.norm()/delta.norm())-1), 1e-6)
        self.assertIn('destination_columns', audit)
        self.assertIn('scale', audit)
        intended = torch.zeros_like(delta)
        intended[:, audit['destination_columns']] = audit['scale'] * delta[:, self.columns]
        residual = actual-intended
        self.assertAlmostEqual(audit['rounding_residual_frobenius'], float(residual.norm()), places=16)
        self.assertAlmostEqual(audit['rounding_residual_max_abs'], float(residual.abs().max()), places=16)
        self.assertEqual(audit['changed_columns'], 3)

    def test_seed_stable_under_interleaving_and_distinct_per_layer(self):
        first, audit = b.random_target(self.base, self.delta, self.columns, 123, 'L12')
        _, other = b.random_target(self.base, self.delta, self.columns, 123, 'L13')
        torch.randn(128)
        repeated, again = b.random_target(self.base, self.delta, self.columns, 123, 'L12')
        self.assertTrue(torch.equal(first, repeated))
        self.assertEqual(audit, again)
        self.assertIn('destination_columns', audit)
        self.assertNotEqual(audit['destination_columns'], other['destination_columns'])

    def test_source_columns_must_equal_observed_support(self):
        for columns in ([1, 3], [1, 3, 6], [1, 1, 7], [7, 3, 1]):
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, 'source|Source'):
                b.random_target(self.base, self.delta, columns, 123, 'L12')

    def test_same_norm_wrong_support_is_rejected(self):
        target, audit = b.random_target(self.base, self.delta, self.columns, 123, 'L12')
        self.assertIn('destination_columns', audit)
        outside = next(index for index in range(8) if index not in audit['support_columns'])
        target[0, outside] += 0.01
        with self.assertRaisesRegex(ValueError, 'columns'):
            b.audit_target(self.base, target, self.delta, audit['destination_columns'])


if __name__ == '__main__':
    unittest.main()
