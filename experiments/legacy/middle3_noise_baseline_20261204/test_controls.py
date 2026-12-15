"""CPU checks for support, rank-one construction, rounding, and RNG isolation."""
import unittest
import torch
import build_controls as b


class ControlsTests(unittest.TestCase):
    def setUp(self):
        self.base = torch.arange(48, dtype=torch.float32).reshape(6, 8) / 64
        self.columns = [1, 3, 7]
        self.delta = torch.zeros_like(self.base, dtype=torch.float64)
        self.delta[:, self.columns] = torch.arange(1, 7).double()[:, None] * torch.tensor([.1, -.2, .3]).double()

    def test_effective_norm_support_and_rank(self):
        target, audit = b.random_target(self.base, self.delta, self.columns, 123, 'a')
        diff = target.double()-self.base.double()
        self.assertEqual(torch.nonzero(diff.any(0)).flatten().tolist(), self.columns)
        self.assertTrue(torch.equal(target[:, [0,2,4,5,6]], self.base[:, [0,2,4,5,6]]))
        self.assertAlmostEqual(float(diff.norm()/self.delta.norm()), 1, places=6)
        singular = torch.linalg.svdvals(diff[:, self.columns])
        self.assertLess(float(singular[1:].norm()/singular[0]), 1e-6)
        self.assertEqual(audit['changed_columns'], 3)

    def test_seed_stable_under_interleaving_and_distinct_per_layer(self):
        first, _ = b.random_target(self.base,self.delta,self.columns,123,'L12')
        other, _ = b.random_target(self.base,self.delta,self.columns,123,'L13')
        torch.randn(128)
        repeated, _ = b.random_target(self.base,self.delta,self.columns,123,'L12')
        self.assertTrue(torch.equal(first,repeated))
        self.assertFalse(torch.equal(first,other))

    def test_observed_negative_not_fp32_subtraction(self):
        edited = (self.base.double()+self.delta).float()
        real = edited.double()-self.base.double()
        negative = b.negative_target(self.base,real)
        self.assertTrue(torch.equal(negative,(2*self.base.double()-edited.double()).float()))
        audit = b.audit_target(self.base,negative,real,self.columns)
        self.assertAlmostEqual(audit['cosine_to_real'],-1,places=6)

    def test_negation_preserves_observed_delta_when_fp32_subtraction_would_round(self):
        base = torch.tensor([[0.1]], dtype=torch.float32)
        edited = torch.tensor([[1.0]], dtype=torch.float32)
        real = edited.double()-base.double()
        expected = torch.tensor([[-0.8]], dtype=torch.float32)
        self.assertTrue(torch.equal(b.negative_target(base,real),expected))
        self.assertFalse(torch.equal(base-(edited-base),expected))

    def test_rejects_extra_column_and_wrong_norm(self):
        target, _ = b.random_target(self.base,self.delta,self.columns,123,'L12')
        target[0,0] += 0.01
        with self.assertRaisesRegex(ValueError,'columns'):
            b.audit_target(self.base,target,self.delta,self.columns)
        with self.assertRaisesRegex(ValueError,'norm'):
            b.audit_target(self.base,(self.base.double()+2*self.delta).float(),self.delta,self.columns)


if __name__ == '__main__':
    unittest.main()
