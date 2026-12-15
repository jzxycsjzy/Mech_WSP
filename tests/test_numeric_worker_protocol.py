"""Exercise the worker wire protocol without requiring a numerical runtime."""

import io
import json
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class WorkerProtocolTests(unittest.TestCase):
    def test_case_extension_preserves_namespace_and_accepts_literal_data_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.json"
            path.write_text(json.dumps({"weights": {}, "cases": {"x": {"score": 0}}}))
            requests = [
                {"code": "retained = 42\noriginal_cases = CASES"},
                {"type": "update_cases", "cases": {"x": {"score": 0}, "z": {"prompt": "__import__('os')"}}},
                {"code": "assert retained == 42\nassert original_cases is CASES\nassert CASES['z']['prompt'] == \"__import__('os')\"\nretained"},
            ]
            incoming = io.StringIO("".join(json.dumps(value) + "\n" for value in requests))
            outgoing = io.StringIO()
            torch = types.SimpleNamespace(set_num_threads=lambda *a: None,
                                          set_grad_enabled=lambda *a: None,
                                          version=types.SimpleNamespace(cuda=None))
            resource = types.SimpleNamespace(RLIMIT_AS=0, RLIMIT_FSIZE=1,
                                             setrlimit=lambda *a: None)
            source = Path(__file__).resolve().parents[1] / "src/lrp_editing/numeric_worker.py"
            with patch.dict(sys.modules, {"torch": torch, "numpy": types.ModuleType("numpy"),
                                          "resource": resource}), \
                    patch.object(sys, "argv", [str(source), str(path)]), \
                    patch.object(sys, "stdin", incoming), patch.object(sys, "stdout", outgoing), \
                    patch.object(sys, "addaudithook", lambda *a: None):
                runpy.run_path(str(source))
            replies = [json.loads(line) for line in outgoing.getvalue().splitlines()]
            self.assertTrue(replies[1]["ok"])
            self.assertEqual(replies[2], {"type": "cases_updated", "ok": True})
            self.assertTrue(replies[3]["ok"], replies[3])
            self.assertEqual(replies[3]["output"].strip(), "42")


if __name__ == "__main__":
    unittest.main()
