import unittest
from types import SimpleNamespace

from lrp_editing.evolution.batching import PlannedTaskSelectionPolicy


class PlannedBatchTests(unittest.TestCase):
    def test_complete_epoch_tail_boundary_and_resume(self):
        plan = (("a", "b"), ("c",), ("d", "e"))
        policy = PlannedTaskSelectionPolicy(plan)
        cases = [SimpleNamespace(case_id=key) for key in "abcde"]
        first = [policy.select(cases, i) for i in range(3)]
        self.assertEqual([x.case_ids for x in first], list(plan))
        self.assertEqual([key for x in first for key in x.case_ids], list("abcde"))
        self.assertEqual(policy.select(cases, 3).case_ids, plan[0])
        self.assertEqual(policy.select(cases, 3).provenance["epoch"], 1)
        resumed = PlannedTaskSelectionPolicy(plan)
        self.assertEqual(resumed.select(cases, 2), first[2])

    def test_unknown_or_missing_cases_and_negative_iteration_fail_closed(self):
        policy = PlannedTaskSelectionPolicy((("a",), ("b",)))
        with self.assertRaises(ValueError):
            policy.select([SimpleNamespace(case_id="a")], 0)
        with self.assertRaises(ValueError):
            policy.select([SimpleNamespace(case_id=k) for k in "abc"], 0)
        with self.assertRaises(ValueError):
            policy.select([SimpleNamespace(case_id=k) for k in "ab"], -1)


if __name__ == "__main__":
    unittest.main()
