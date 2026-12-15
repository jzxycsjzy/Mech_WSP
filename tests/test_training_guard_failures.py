"""Run the actual guard method without loading torch or a target model."""

import ast
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace


@dataclass
class ArtifactRef:
    uri: str
    kind: str
    sha256: str


@dataclass
class Case:
    case_id: str

    def to_dict(self):
        return {"key": self.case_id, "prompt": "say PASS"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def guard_method(generation_record):
    # Compile the real method unchanged. Only GPU generation and the store boundary
    # are supplied below; importing the full host would require torch on this machine.
    path = Path(__file__).resolve().parents[1] / "src/lrp_editing/evolution/runtime.py"
    tree = ast.parse(path.read_text())
    host = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EditingHost"
    )
    method = next(
        node
        for node in host.body
        if isinstance(node, ast.FunctionDef) and node.name == "training_guard"
    )
    namespace = {
        "json": json,
        "ArtifactRef": ArtifactRef,
        "asdict": asdict,
        "write_json4": write_json,
        "generation_record": generation_record,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["training_guard"]


class TrainingGuardFailureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fail_case = "off-batch"
        self.generated = []

        def generate(backend, evaluator, case):
            self.generated.append(case.case_id)
            if case.case_id == self.fail_case:
                raise RuntimeError("inference transport failed")
            return {
                "case_id": case.case_id,
                "generation": {"token_ids": [1]},
                "score": {"strict_prompt": True, "strict_instructions": [True]},
            }

        def save(relative, value, *, kind):
            path = self.root / relative
            write_json(path, value)
            return ArtifactRef(relative, kind, hashlib.sha256(path.read_bytes()).hexdigest())

        def read(ref):
            path = self.root / ref.uri
            if hashlib.sha256(path.read_bytes()).hexdigest() != ref.sha256:
                raise ValueError("artifact checksum mismatch")
            return json.loads(path.read_text())

        self.host = SimpleNamespace(
            config=SimpleNamespace(editor=SimpleNamespace(official_checker_only=True)),
            store=SimpleNamespace(run_dir=self.root, write_json=save),
            manifest={"splits": {"train": ["mini-batch", "off-batch", "last-case"]}},
            backend=SimpleNamespace(),
            evaluator=SimpleNamespace(),
            read_artifact=read,
            dataset=SimpleNamespace(
                select=lambda ids: tuple(Case(i) for i in ids), assert_unchanged=lambda: None
            ),
        )
        self.host.training_guard = MethodType(guard_method(generate), self.host)

    def test_off_batch_operational_failure_aborts_without_publishing_guard(self):
        with self.assertRaisesRegex(RuntimeError, "inference transport failed"):
            self.host.training_guard("sha256:seed")
        self.assertEqual(self.generated, ["mini-batch", "off-batch"])
        self.assertFalse((self.root / "training_guards/seed.ref.json").exists())
        self.assertFalse((self.root / "training_guards/seed.json").exists())

    def test_recovered_backend_retries_complete_guard_without_poisoned_cache(self):
        with self.assertRaisesRegex(RuntimeError, "inference transport failed"):
            self.host.training_guard("sha256:seed")
        self.fail_case = None
        self.generated.clear()
        ref, guard, rollouts = self.host.training_guard("sha256:seed")
        self.assertEqual(self.generated, ["mini-batch", "off-batch", "last-case"])
        self.assertEqual(rollouts, 3)
        self.assertEqual(self.host.read_artifact(ref), guard)
        self.assertTrue(all("score" in row and "error" not in row for row in guard["records"]))
        self.generated.clear()
        self.assertEqual(self.host.training_guard("sha256:seed")[2], 0)
        self.assertEqual(self.generated, [])

    def test_official_mode_rejects_an_existing_guard_with_operational_error_rows(self):
        self.host.config.editor.official_checker_only = False
        ref, guard, _ = self.host.training_guard("sha256:seed")
        self.assertEqual(guard["records"][1]["error_type"], "RuntimeError")
        self.assertEqual(self.host.read_artifact(ref), guard)
        self.host.config.editor.official_checker_only = True
        self.generated.clear()
        with self.assertRaisesRegex((ValueError, RuntimeError), "guard.*(error|failed|invalid)"):
            self.host.training_guard("sha256:seed")
        self.assertEqual(self.generated, [])

    def test_legacy_mode_preserves_error_rows_and_guard_cache(self):
        self.host.config.editor.official_checker_only = False
        _, guard, rollouts = self.host.training_guard("sha256:seed")
        self.assertEqual(rollouts, 3)
        self.assertEqual(guard["records"][1]["error"], "inference transport failed")
        self.generated.clear()
        self.assertEqual(self.host.training_guard("sha256:seed")[2], 0)
        self.assertEqual(self.generated, [])


if __name__ == "__main__":
    unittest.main()
