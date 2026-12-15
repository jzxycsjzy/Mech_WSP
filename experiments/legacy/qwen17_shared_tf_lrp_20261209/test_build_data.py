"""Data-contract tests: historical identity, separation, and complete batching."""

import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent


class FrozenDataTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "build_data.py"
        self.assertTrue(path.is_file(), "The frozen data builder is not implemented")
        spec = importlib.util.spec_from_file_location("study_build_data", path)
        self.builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.builder)
        self.sources = {
            path.name: path.read_bytes()
            for path in (ROOT / "data" / "sources").iterdir()
            if path.is_file()
        }

    def test_recovers_exact_historical_bytes_and_unchanged_constraints(self):
        files, protocol = self.builder.build_bundle(self.sources)
        expected = {
            "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
            "data/historical_train379.jsonl": "d32a60a03ae6ab1b77af03e28365414734e68ff80d2f090d0ec8af5b881b16e8",
            "data/test.jsonl": "46ba7a8ecefc330029fcace0657ce06f16ca33795c662498a32e56c32edcc44e",
        }
        for path, digest in expected.items():
            self.assertEqual(hashlib.sha256(files[path]).hexdigest(), digest)
        rows = [json.loads(line) for line in files["data/input_data.jsonl"].splitlines()]
        lookup = {str(row["key"]): row for row in rows}
        self.assertIn("at least 3 placeholders", lookup["2785"]["prompt"])
        original = {str(row["key"]): row for row in map(json.loads, self.sources["huggingface_ifeval.jsonl"].splitlines())}
        for split in ("train", "development"):
            for case_id in protocol["fixed_splits"][split]:
                self.assertEqual(lookup[case_id], original[case_id])
        self.assertEqual(lookup["1203"]["instruction_id_list"], ["keywords:frequency", "keywords:frequency"])
        self.assertEqual(lookup["1203"]["kwargs"], original["1203"]["kwargs"])

    def test_splits_are_disjoint_complete_and_preserve_test_order(self):
        files, protocol = self.builder.build_bundle(self.sources)
        splits = protocol["fixed_splits"]
        self.assertEqual({name: len(ids) for name, ids in splits.items()}, {"train": 190, "development": 189, "test": 162})
        joined = [case_id for ids in splits.values() for case_id in ids]
        self.assertEqual(len(set(joined)), 541)
        historical = json.loads(self.sources["historical_protocol.json"])
        self.assertEqual(splits["test"], historical["splits"]["test"])
        self.assertEqual(set(joined), {str(json.loads(line)["key"]) for line in files["data/input_data.jsonl"].splitlines()})
        self.assertEqual(protocol["instruction_instance_counts"], {"train": 291, "development": 291, "test": 252})

    def test_batches_cover_every_training_case_once_without_mixing_primary(self):
        files, protocol = self.builder.build_bundle(self.sources)
        batches = protocol["training_batches"]
        lookup = {str(row["key"]): row for row in map(json.loads, files["data/input_data.jsonl"].splitlines())}
        self.assertEqual(len(batches), 72)
        self.assertEqual(Counter(map(len, batches)), {3: 55, 2: 8, 1: 9})
        flattened = [case_id for batch in batches for case_id in batch]
        self.assertEqual(flattened, protocol["fixed_splits"]["train"])
        self.assertEqual(len(set(flattened)), 190)
        for batch, metadata in zip(batches, protocol["training_batch_metadata"], strict=True):
            primaries = {lookup[case_id]["instruction_id_list"][0] for case_id in batch}
            self.assertEqual(primaries, {metadata["primary_constraint"]})
            self.assertEqual(batch, metadata["case_ids"])
        for row in protocol["categories"]:
            self.assertGreater(row["train"], 0)
            self.assertGreater(row["development"], 0)
            self.assertLessEqual(abs(row["train"] - row["development"]), 1)

    def test_tampered_source_is_rejected_before_constructing_split(self):
        self.sources["historical_pilot.jsonl"] += b"\n"
        with self.assertRaisesRegex(ValueError, "Source checksum"):
            self.builder.build_bundle(self.sources)

    def test_batch_shuffle_interleaves_types_without_changing_split_membership(self):
        _, protocol = self.builder.build_bundle(self.sources)
        membership_hashes = {
            "train": "0a750917cf86de734019c7b72dcdbf24707d474dca91d66537a67f4c36cf6e2e",
            "development": "26d26315899013dd797748d3c553fca76c12c25d2342b1696fd6604b4b00096a",
            "test": "e1b897740aa1628c462b7e589b4d4d4a9e59cb71270b37b67898f1c18885c4cd",
        }
        for split, expected in membership_hashes.items():
            encoded = json.dumps(sorted(protocol["fixed_splits"][split])).encode()
            self.assertEqual(hashlib.sha256(encoded).hexdigest(), expected)
        dev_order = json.dumps(protocol["fixed_splits"]["development"]).encode()
        self.assertEqual(hashlib.sha256(dev_order).hexdigest(), "7f321a6599c04ef53f1bfdfbc1c3b2b3b032a9422536445e38e93626201fb53e")
        self.assertEqual(protocol["training_batches"][:3], [
            ["1481", "2925", "1548"], ["2464", "3241", "1154"], ["3691", "292", "1268"]
        ])
        tags = [batch["primary_constraint"] for batch in protocol["training_batch_metadata"]]
        self.assertGreater(1 + sum(a != b for a, b in zip(tags, tags[1:])), 25)

    def test_validation_rejects_leakage_and_missing_batch_tail(self):
        files, protocol = self.builder.build_bundle(self.sources)
        leaked = copy.deepcopy(protocol)
        leaked["fixed_splits"]["development"][0] = leaked["fixed_splits"]["train"][0]
        with self.assertRaisesRegex(ValueError, "disjoint|coverage|duplicate"):
            self.builder.validate_bundle(files, leaked)
        missing_tail = copy.deepcopy(protocol)
        missing_tail["training_batches"][-1].pop()
        with self.assertRaisesRegex(ValueError, "batch|Batch"):
            self.builder.validate_bundle(files, missing_tail)

    def test_rebuild_is_deterministic_and_existing_files_are_never_overwritten(self):
        first = self.builder.build_bundle(self.sources)
        self.assertEqual(first, self.builder.build_bundle(self.sources))
        with tempfile.TemporaryDirectory(prefix="data-test-", dir=ROOT) as folder:
            target = Path(folder)
            self.builder.write_bundle(target, *first)
            self.builder.write_bundle(target, *first)
            test_path = target / "data" / "test.jsonl"
            test_path.write_bytes(b"sentinel")
            with self.assertRaisesRegex(ValueError, "Frozen file differs"):
                self.builder.write_bundle(target, *first)
            self.assertEqual(test_path.read_bytes(), b"sentinel")


if __name__ == "__main__":
    unittest.main()
