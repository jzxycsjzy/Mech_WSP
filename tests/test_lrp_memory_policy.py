"""Pure resource-policy regressions; safe to run without torch or model weights."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class MemoryPolicyTests(unittest.TestCase):
    def test_attention_memory_cap_preserves_short_batches_and_scales_quadratically(self):
        from external.debug_xai.memory_policy import connection_chunk_size

        for requested, length, heads, want in (
            (16, 388, 16, 16), (16, 1024, 16, 16), (16, 1930, 16, 4),
            (16, 4096, 16, 1), (2, 1930, 16, 2), (16, 1930, 32, 2),
            (16, 1, 16, 1), (3, 1930, 16, 3),
        ):
            with self.subTest(length=length, heads=heads, requested=requested):
                self.assertEqual(connection_chunk_size(requested, length, heads, 4), want)
        self.assertEqual(connection_chunk_size(16, 1930, 16, 2), 8)
        for invalid in (0, -1, True):
            with self.assertRaises(ValueError):
                connection_chunk_size(invalid, 1930, 16, 4)



if __name__ == "__main__":
    unittest.main()
