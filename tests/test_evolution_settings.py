import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lrp_editing.data import Dataset
from lrp_editing.evolution.settings import (
    load_settings,
    prepare,
    split_dataset,
    validate_prepared,
)
from lrp_editing.io import file_hash


class EvolutionSettingsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.train_ids = ["edit-d", "edit-a", "edit-c", "edit-b"]
        self.dataset_path = self.root / "input.jsonl"
        self.rows = [
            {
                "key": case_id,
                "prompt": f"{case_id}: say PASS.",
                "instruction_id_list": ["synthetic:pass"],
                "kwargs": [{}],
            }
            for case_id in [*self.train_ids, *(f"heldout-{i}" for i in range(6))]
        ]
        self.write_dataset()
        self.model = self.root / "model"
        self.model.mkdir()
        for name in (
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ):
            (self.model / name).write_text("{}", encoding="utf-8")
        self.upstream = self.root / "upstream"
        for name in ("__init__.py", "v2/__init__.py", "v2/core/engine.py"):
            source = self.upstream / "src/autosaddler" / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("# synthetic source\n", encoding="utf-8")
        self.evaluator = self.root / "evaluator"
        self.evaluator.mkdir()
        checker = self.evaluator / "checker.py"
        checker.write_text("# synthetic evaluator\n", encoding="utf-8")
        self.write_json(
            self.evaluator / "provenance.json", {"files": {"checker.py": file_hash(checker)}}
        )
        english = self.root / "nltk/tokenizers/punkt_tab/english"
        english.mkdir(parents=True)
        for name in (
            "abbrev_types.txt",
            "collocations.tab",
            "ortho_context.tab",
            "sent_starters.txt",
        ):
            (english / name).write_text("synthetic\n", encoding="utf-8")
        self.editing = {
            "data": {
                "path": "input.jsonl",
                "evaluator_root": "evaluator",
                "nltk_data": "nltk",
                "edit_case_ids": self.train_ids,
            },
            "model": {"name_or_path": "./model", "local_files_only": True},
            "editor": {
                "prompt_template": "legacy",
                "numeric_python": None,
                "max_cases_per_pass": 2,
            },
        }
        self.evolution = {
            "schema": "lrp-autosaddler/v1",
            "editing_config": "editing.json",
            "autosaddler_root": "upstream",
            "manifest_path": "manifest.json",
            "run_root": "runs",
            "artifact_root": None,
            "epochs": 3,
            "batch_size": 2,
            "seed": 42,
            "session_timeout_seconds": 120,
            "session_retries": 0,
            "threads": 1,
            "development_size": 2,
            "editor_transport": "openai",
        }

    def write_json(self, path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def write_dataset(self):
        self.dataset_path.write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )

    def load(self):
        self.write_json(self.root / "editing.json", self.editing)
        path = self.root / "evolution.json"
        self.write_json(path, self.evolution)
        return load_settings(path)

    def test_training_ids_drive_iterations_and_complete_disjoint_splits(self):
        settings = self.load()
        self.assertEqual(settings.iterations, 6)
        dataset = Dataset.load(self.dataset_path)
        splits = split_dataset(dataset, settings.editing.data.edit_case_ids, 42, 2)
        self.assertEqual(splits["train"], self.train_ids)
        self.assertEqual(
            [len(splits[key]) for key in ("train", "development", "test")], [4, 2, 4]
        )
        combined = [case_id for ids in splits.values() for case_id in ids]
        self.assertEqual(len(combined), len(set(combined)))
        self.assertEqual(set(combined), {str(row["key"]) for row in self.rows})
        self.assertEqual(splits, split_dataset(dataset, self.train_ids, 42, 2))
        self.assertNotEqual(splits, split_dataset(dataset, self.train_ids, 43, 2))
        self.assertEqual(
            splits["development"], split_dataset(dataset, self.train_ids, 42, 3)["development"][:2]
        )
        dataset.assert_unchanged()

    def test_nondivisible_batch_uses_configured_training_count(self):
        self.evolution["batch_size"] = 3
        self.editing["editor"]["max_cases_per_pass"] = 3
        with self.assertRaisesRegex(ValueError, "divid"):
            self.load()

    def test_training_ids_must_be_explicit_nonempty_and_present(self):
        for ids, message in (
            (None, "nonempty"),
            ([], "nonempty"),
            (["missing", "edit-a"], "Unknown"),
        ):
            with self.subTest(ids=ids):
                self.editing["data"]["edit_case_ids"] = ids
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_duplicate_requested_and_dataset_ids_are_rejected(self):
        self.editing["data"]["edit_case_ids"] = ["edit-a", "edit-a"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load()
        self.editing["data"]["edit_case_ids"] = self.train_ids
        self.rows.append(self.rows[0])
        self.write_dataset()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load()

    def test_development_size_is_bounded_by_actual_remaining_cases(self):
        for size in (0, 6, 7):
            with self.subTest(size=size):
                self.evolution["development_size"] = size
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    self.load()
        for i in range(6, 530):
            self.rows.append({**self.rows[-1], "key": f"heldout-{i}"})
        self.write_dataset()
        self.evolution["development_size"] = 525
        self.assertEqual(self.load().development_size, 525)

    def test_explicit_holdout_ids_are_rejected_in_owned_split_protocol(self):
        self.editing["data"]["holdout_case_ids"] = ["heldout-0"]
        with self.assertRaisesRegex(ValueError, "holdout"):
            self.load()

    def test_model_source_and_run_storage_cannot_overlap(self):
        for run_root in ("model", "model/runs", "."):
            with self.subTest(run_root=run_root):
                self.evolution["run_root"] = run_root
                with self.assertRaisesRegex(ValueError, "source model"):
                    self.load()

    def test_prepared_manifest_records_generic_inputs_and_detects_dataset_drift(self):
        settings = self.load()
        manifest = prepare(settings)
        saved = settings.manifest_path.read_bytes()
        self.assertEqual(manifest["counts"], {"train": 4, "development": 2, "test": 4})
        self.assertEqual(manifest["dataset_sha256"], file_hash(self.dataset_path))
        self.assertEqual(manifest["splits"]["train"], self.train_ids)
        self.assertEqual(manifest["iterations"], 6)
        self.assertNotIn("training_caveats", manifest)
        self.assertEqual(validate_prepared(settings), manifest)
        self.rows[-1]["prompt"] = "Changed held-out input."
        self.write_dataset()
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(settings)
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(settings)
        self.assertEqual(settings.manifest_path.read_bytes(), saved)

    def test_prepared_manifest_detects_source_and_configuration_drift(self):
        settings = self.load()
        prepare(settings)
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(replace(settings, seed=99))
        (self.model / "model.safetensors").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(settings)

    def test_configured_training_artifacts_are_pinned(self):
        artifact_root = self.root / "artifacts"
        case_dir = artifact_root / "edit-d"
        case_dir.mkdir(parents=True)
        (case_dir / "graph.json").write_text("{}", encoding="utf-8")
        self.write_json(case_dir / "index.json", {"edit-d": {"graph": "graph.json"}})
        self.evolution["artifact_root"] = "artifacts"
        settings = self.load()
        manifest = prepare(settings)
        self.assertIn(str(case_dir / "graph.json"), manifest["source_hashes"])
        (case_dir / "graph.json").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(settings)

    def test_unknown_evolution_fields_are_rejected(self):
        self.evolution["unexpected"] = True
        with self.assertRaisesRegex(ValueError, "exactly"):
            self.load()

    def fixed_protocol(self):
        self.evolution["fixed_splits"] = {
            "train": self.train_ids,
            "development": ["heldout-5", "heldout-1"],
            "test": ["heldout-0", "heldout-2", "heldout-3", "heldout-4"],
        }
        self.evolution["training_batches"] = [self.train_ids[:2], [self.train_ids[2]], [self.train_ids[3]]]

    def test_explicit_splits_and_tail_batches_are_pinned(self):
        self.fixed_protocol()
        settings = self.load()
        self.assertEqual(settings.batches_per_epoch, 3)
        self.assertEqual(settings.iterations, 9)
        manifest = prepare(settings)
        self.assertEqual(manifest["splits"], self.evolution["fixed_splits"])
        self.assertEqual(manifest["settings"]["training_batches"], self.evolution["training_batches"])
        self.assertEqual(validate_prepared(settings), manifest)

    def test_explicit_splits_reject_overlap_omissions_and_training_drift(self):
        for error in ("overlap", "missing", "train", "duplicate", "dev_size"):
            with self.subTest(error=error):
                self.fixed_protocol()
                splits = self.evolution["fixed_splits"]
                if error == "overlap":
                    splits["test"][0] = splits["development"][0]
                elif error == "missing":
                    splits["test"].pop()
                elif error == "train":
                    splits["train"] = list(reversed(self.train_ids))
                elif error == "duplicate":
                    splits["test"][0] = splits["test"][1]
                else:
                    splits["test"].append(splits["development"].pop())
                with self.assertRaises(ValueError):
                    self.load()

    def test_batch_plan_rejects_duplicate_omitted_heldout_and_oversize_cases(self):
        for batches in (
            [["edit-d", "edit-a"], ["edit-c", "edit-c"]],
            [["edit-d", "edit-a"], ["edit-c"]],
            [["edit-d", "edit-a"], ["edit-c", "heldout-0"]],
            [self.train_ids],
            [],
        ):
            with self.subTest(batches=batches):
                self.fixed_protocol()
                self.evolution["training_batches"] = batches
                with self.assertRaises(ValueError):
                    self.load()

    def test_batch_plan_keeps_secondary_checks_but_rejects_mixed_primary(self):
        self.fixed_protocol()
        self.rows[0]["instruction_id_list"].append("synthetic:secondary")
        self.rows[0]["kwargs"].append({"value": 3})
        self.write_dataset()
        self.assertEqual(self.load().iterations, 9)
        self.rows[1]["instruction_id_list"] = ["synthetic:different"]
        self.write_dataset()
        with self.assertRaisesRegex(ValueError, "primary"):
            self.load()


if __name__ == "__main__":
    unittest.main()
