import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

import runner


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def fixture(case_id="2825", split="test"):
    value = {
        "key": int(case_id),
        "prompt": "Write one word.",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 1}],
    }
    generation = {
        "case_id": case_id, "response": "Word", "raw_response": "Word",
        "reasoning": "", "token_ids": [42, 151645],
        "generated_tokens": 2, "finish_reason": "eos",
    }
    score = {"strict_prompt": True, "loose_prompt": True,
             "strict_instructions": [True], "loose_instructions": [True]}
    case = {
        "case_id": case_id, "split": split, "case_fingerprint": digest(value),
        "input": value,
        "model_input": {"rendered_prompt": "prompt", "input_token_ids": [23],
                        "attention_mask": [1]},
        "historical": {"base": {"generation": generation, "score": score},
                       "both": {"generation": generation, "score": score}},
    }
    record = {
        **{k: case[k] for k in ("case_id", "split", "case_fingerprint", "input", "model_input")},
        "generation": copy.deepcopy(generation), "score": copy.deepcopy(score),
        "response_lines": ["Word"],
        "quality_indicators": {"empty_response": False, "length_limit": False, "flags": [],
                               "note": "Mechanical degeneration indicators, not a complete semantic-quality judge."},
        "condition": "base", "stage": "preflight",
        "protocol_sha256": "1" * 64, "model_audit_sha256": "2" * 64,
        "historical_reproduction": {
            "token_ids": True, "response": True, "raw_response": True, "reasoning": True,
            "finish_reason": True, "generated_tokens": True, "strict_prompt": True,
            "loose_prompt": True, "strict_instructions": True, "loose_instructions": True,
        },
    }
    record["record_sha256"] = digest(record)
    return case, record


def rehash(row):
    row.pop("record_sha256", None)
    row["record_sha256"] = digest(row)


def controls_fixture(directory):
    base = {runner.L12: "1" * 64, runner.L13: "2" * 64, "other": "3" * 64}
    edited = {runner.L12: "4" * 64, runner.L13: "5" * 64}
    weights = {"base_parameter_hashes": base, "edited_parameter_hashes": edited}
    conditions = {}
    for name in ("base", "edited", "columns_random_00", "columns_random_01", "columns_random_02"):
        filename, sha = None, None
        parameters = dict(base)
        if name != "base":
            filename = f"controls/{name}.safetensors"
            target = directory / filename
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(name.encode())
            sha = hashlib.sha256(name.encode()).hexdigest()
            parameters.update(edited if name == "edited" else {
                runner.L12: "6" * 64, runner.L13: "7" * 64})
        norms = {} if name == "base" else {parameter: {
            "effective_frobenius": 5.0, "expected_frobenius": 5.0,
            "frobenius_relative_tolerance": 1e-6, "support_columns": list(range(128)),
            "shape": [1024, 3072], "changed_columns": 128,
        } for parameter in (runner.L12, runner.L13)}
        family = "base" if name == "base" else "real" if name == "edited" else "column_permutation"
        seed = 2026120410 + int(name[-2:]) if name.startswith("columns_random_") else None
        if seed is not None:
            for parameter, audit in norms.items():
                material = f"middle3-random-columns/v1|column_permutation|{seed}|{parameter}"
                audit.update(source_columns=list(range(128)), destination_columns=list(range(191,63,-1)),
                    support_columns=list(range(64,192)), overlap_columns=list(range(64,128)),
                    overlap_count=64, fixed_points=0, scale=1.0, seed=seed,
                    subseed=int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") & ((1 << 63)-1),
                    rounding_residual_frobenius=0.0, rounding_residual_relative_frobenius=0.0,
                    rounding_residual_max_abs=0.0)
        conditions[name] = dict(tensor_file=filename, tensor_sha256=sha,
                                parameter_hashes=parameters, norms=norms, family=family, seed=seed)
    audit_dir = directory / "audit"
    audit_dir.mkdir()
    (audit_dir / "source.json").write_bytes(b"source")
    (audit_dir / "audited_tensors.safetensors").write_bytes(b"artifact")
    source_audit = dict(path="audit/source.json", sha256=hashlib.sha256(b"source").hexdigest(),
                        artifact="audit/audited_tensors.safetensors",
                        artifact_sha256=hashlib.sha256(b"artifact").hexdigest())
    return weights, {"schema": "middle3-random-columns-controls/v1", "source_audit": source_audit,
                     "condition_order": list(conditions), "seeds": [2026120410,2026120411,2026120412], "conditions": conditions}


class ControlsTests(unittest.TestCase):
    def setUp(self):
        # Tiny opaque fixture file stands in for the immutable source artifact.
        # Real loader SHA checking stays active, including replacement attacks.
        pinned = patch.object(runner, "SOURCE_TENSOR_SHA256", hashlib.sha256(b"artifact").hexdigest())
        pinned.start()
        self.addCleanup(pinned.stop)

    def test_effective_fp32_delta_norm_and_support_are_measured(self):
        base = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32)
        target = np.array([[10, 23, 30], [40, 54, 60]], dtype=np.float32)
        audit = dict(effective_frobenius=5.0, expected_frobenius=5.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[1])
        measured = runner.verify_control_delta(base, target, audit, "test")
        self.assertEqual(measured["effective_frobenius"], 5.0)
        self.assertEqual(measured["support_columns"], [1])
        self.assertEqual(measured["nonzero_elements"], 2)

    def test_equal_norm_cannot_hide_wrong_columns(self):
        base = np.zeros((2, 3), dtype=np.float32)
        target = np.array([[3, 0, 0], [4, 0, 0]], dtype=np.float32)
        audit = dict(effective_frobenius=5.0, expected_frobenius=5.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[1])
        with self.assertRaisesRegex(ValueError, "support"):
            runner.verify_control_delta(base, target, audit, "test")

    def test_effective_norm_is_required_after_fp32_rounding(self):
        base = np.full((1, 2), 1e8, dtype=np.float32)
        target = base.copy()
        target[0, 1] += np.float32(9.0)
        audit = dict(effective_frobenius=9.0, expected_frobenius=9.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[1])
        with self.assertRaisesRegex(ValueError, "norm"):
            runner.verify_control_delta(base, target, audit, "test")

    def test_norm_tolerance_uses_the_real_reference_as_denominator(self):
        audit = dict(effective_frobenius=1.0000010000005, expected_frobenius=1.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[1])
        with self.assertRaisesRegex(ValueError, "norm"):
            runner.validate_norm_spec(audit, "test")

    def test_valid_manifest_freezes_each_complete_parameter_map(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            self.assertEqual(runner.validate_controls(manifest, path, weights), manifest)

    def test_controls_reject_outside_scope_hash_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            manifest["conditions"]["columns_random_00"]["parameter_hashes"]["other"] = "8" * 64
            with self.assertRaisesRegex(ValueError, "outside.*scope|unedited"):
                runner.validate_controls(manifest, path, weights)

    def test_controls_reject_wrong_edited_anchor_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            manifest["conditions"]["edited"]["parameter_hashes"][runner.L12] = "8" * 64
            with self.assertRaisesRegex(ValueError, "edited anchor"):
                runner.validate_controls(manifest, path, weights)

    def test_controls_reject_corrupt_artifact_before_tensor_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            (path / "controls/columns_random_00.safetensors").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "control tensor"):
                runner.validate_controls(manifest, path, weights)

    def test_controls_reject_changed_independent_audit_source(self):
        for relative in ("audit/source.json", "audit/audited_tensors.safetensors"):
            with self.subTest(path=relative), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                weights, manifest = controls_fixture(path)
                (path / relative).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "control source"):
                    runner.validate_controls(manifest, path, weights)

    def test_controls_reject_resealed_replacement_source_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            replacement = b"replaced source artifact"
            (path / "audit/audited_tensors.safetensors").write_bytes(replacement)
            manifest["source_audit"]["artifact_sha256"] = hashlib.sha256(replacement).hexdigest()
            with self.assertRaisesRegex(ValueError, "source.*identity|source.*artifact"):
                runner.validate_controls(manifest, path, weights)

    def test_controls_reject_traversal_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            for bad in ("../escape.safetensors", "/tmp/escape.safetensors", "C:/escape", "controls\\escape"):
                with self.subTest(path=bad):
                    manifest["conditions"]["columns_random_02"]["tensor_file"] = bad
                    with self.assertRaisesRegex(ValueError, "control tensor path"):
                        runner.validate_controls(manifest, path, weights)

    def test_controls_reject_duplicate_or_missing_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            manifest["condition_order"][-1] = "base"
            with self.assertRaisesRegex(ValueError, "condition"):
                runner.validate_controls(manifest, path, weights)

    def test_new_support_is_allowed_but_wrong_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            runner.validate_controls(manifest, path, weights)
            for field, value in (
                ("source_columns", list(range(1,129))),
                ("destination_columns", [64]*128),
                ("destination_columns", list(range(64,191))+[3072]),
                ("destination_columns", list(range(64,191))),
                ("support_columns", list(range(128))),
                ("overlap_columns", []), ("overlap_count", 0), ("fixed_points", 1),
                ("changed_columns", 127), ("expected_frobenius", 6.0),
                ("scale", -1.0), ("subseed", 0),
            ):
                with self.subTest(field=field):
                    changed = copy.deepcopy(manifest)
                    changed["conditions"]["columns_random_00"]["norms"][runner.L12][field] = value
                    with self.assertRaises(ValueError):
                        runner.validate_controls(changed, path, weights)

    def test_gaussian_family_seeds_and_factor_metadata_cannot_enter_new_study(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            weights, manifest = controls_fixture(path)
            for field, value in (("family", "gaussian_rank1"), ("seed", 2026120400)):
                with self.subTest(field=field):
                    changed = copy.deepcopy(manifest)
                    changed["conditions"]["columns_random_00"][field] = value
                    with self.assertRaises(ValueError):
                        runner.validate_controls(changed, path, weights)
            changed = copy.deepcopy(manifest)
            changed["conditions"]["columns_random_00"]["norms"][runner.L12]["r_sha256"] = "a"*64
            with self.assertRaises(ValueError):
                runner.validate_controls(changed, path, weights)

    def test_actual_moved_values_must_preserve_source_row_direction_and_order(self):
        base = np.zeros((2, 5), dtype=np.float32)
        real_delta = np.array([[0, 3, 0, 0, 0], [0, 0, 0, 4, 0]], dtype=np.float64)
        target = np.array([[0, 0, 3, 0, 0], [4, 0, 0, 0, 0]], dtype=np.float32)
        audit = dict(effective_frobenius=5.0, expected_frobenius=5.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[0,2],
                     source_columns=[1,3], destination_columns=[2,0],
                     overlap_columns=[], overlap_count=0, fixed_points=0, changed_columns=2, scale=1.0,
                     rounding_residual_frobenius=0.0, rounding_residual_relative_frobenius=0.0,
                     rounding_residual_max_abs=0.0)
        self.assertTrue(hasattr(runner, "verify_column_permutation"), "Actual transported values need independent verification")
        runner.verify_column_permutation(base, target, real_delta, audit, "test")
        negated = target.copy()
        negated[:, [0,2]] *= -1
        for changed in (target[::-1].copy(), negated):
            with self.assertRaisesRegex(ValueError, "transport|permutation"):
                runner.verify_column_permutation(base, changed, real_delta, audit, "test")
        reversed_mapping = {**audit, "destination_columns": [0,2]}
        with self.assertRaisesRegex(ValueError, "transport|permutation"):
            runner.verify_column_permutation(base, target, real_delta, reversed_mapping, "test")
        rescaled = {**audit, "scale": 2.0, "effective_frobenius": 10.0, "expected_frobenius": 10.0}
        with self.assertRaisesRegex(ValueError, "real.*norm|reference.*norm"):
            runner.verify_column_permutation(base, target*2, real_delta, rescaled, "test")

    def test_outside_destination_must_be_bitwise_unchanged_including_signed_zero(self):
        base = np.zeros((1, 3), dtype=np.float32)
        target = np.array([[-0.0, 1, 0]], dtype=np.float32)
        audit = dict(effective_frobenius=1.0, expected_frobenius=1.0,
                     frobenius_relative_tolerance=1e-6, support_columns=[1])
        with self.assertRaisesRegex(ValueError, "outside|bitwise"):
            runner.verify_control_delta(base, target, audit, "test")


class IntegrityTests(unittest.TestCase):
    def test_cpu_verifier_rejects_tokens_after_an_earlier_eos(self):
        case, record = fixture()
        # This would decode and rescore identically after special-token removal,
        # but greedy batch-one generation must stop at the first EOS.
        record["generation"]["token_ids"] = [151645, 42, 151645]
        record["generation"]["generated_tokens"] = 3
        modules = {
            "data": SimpleNamespace(Case=SimpleNamespace(from_dict=lambda value: value)),
            "quality": SimpleNamespace(quality_flags=lambda row: []),
        }
        evaluator = SimpleNamespace(score=lambda value, response: SimpleNamespace(
            to_dict=lambda: copy.deepcopy(record["score"])))
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: "Word")
        with patch.object(runner, "frozen_module", side_effect=modules.__getitem__):
            verify = runner.output_verifier(evaluator, tokenizer, {151645})
        with self.assertRaisesRegex(ValueError, "earlier EOS"):
            verify(record)
        record["generation"]["token_ids"] = [42, 151645]
        record["generation"]["generated_tokens"] = 2
        verify(record)

    def test_protocol_rejects_resealed_changed_payload(self):
        fixed = {"candidate_id": "expected", "ordered_cases": ["1000497", "2825"]}
        changed = {"candidate_id": "other", "ordered_cases": fixed["ordered_cases"]}
        changed["protocol_sha256"] = digest(changed)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen source"):
                runner.check_protocol(path, {**fixed, "protocol_sha256": digest(fixed)})

    def test_protocol_rejects_changed_payload_with_old_hash(self):
        fixed = {"candidate_id": "expected"}
        protocol = {**fixed, "protocol_sha256": digest(fixed)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(json.dumps({**protocol, "candidate_id": "other"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "protocol_sha256"):
                runner.check_protocol(path, protocol)

    def test_accepts_exact_record(self):
        case, record = fixture()
        runner.validate_record(record, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_rejects_corruption_using_original_hash(self):
        case, record = fixture()
        record["generation"]["response"] = "Modified"
        with self.assertRaisesRegex(ValueError, "record_sha256"):
            runner.validate_record(record, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_rejects_rehashed_wrong_case_identity(self):
        case, record = fixture()
        for field, value in (("case_id", "99"), ("case_fingerprint", "f" * 64),
                             ("input", {}), ("model_input", {}), ("split", "train"),
                             ("stage", "full"), ("condition", "both"),
                             ("protocol_sha256", "9" * 64), ("model_audit_sha256", "0" * 64)):
            with self.subTest(field=field):
                changed = {**record, field: value}
                rehash(changed)
                with self.assertRaisesRegex(ValueError, field):
                    runner.validate_record(changed, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_rejects_rehashed_token_count_discrepancy(self):
        case, record = fixture()
        record["generation"]["generated_tokens"] = 1
        rehash(record)
        with self.assertRaisesRegex(ValueError, "generated_tokens"):
            runner.validate_record(record, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_equal_response_and_scores_cannot_hide_a_token_mismatch(self):
        case, record = fixture()
        record["generation"]["token_ids"][0] = 43
        record["historical_reproduction"]["token_ids"] = False
        rehash(record)
        with self.assertRaisesRegex(ValueError, "historical reproduction.*token_ids"):
            runner.validate_record(record, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_historical_score_lists_must_match_even_with_same_prompt_result(self):
        case, record = fixture()
        case["input"]["instruction_id_list"] *= 2
        case["input"]["kwargs"] *= 2
        case["case_fingerprint"] = record["case_fingerprint"] = digest(case["input"])
        historical = case["historical"]["base"]["score"]
        historical["strict_instructions"] = [True, False]
        historical["loose_instructions"] = [True, False]
        historical["strict_prompt"] = historical["loose_prompt"] = False
        record["score"] = {"strict_prompt": False, "loose_prompt": False,
                           "strict_instructions": [False, True],
                           "loose_instructions": [True, False]}
        record["historical_reproduction"]["strict_instructions"] = False
        rehash(record)
        with self.assertRaisesRegex(ValueError, "historical reproduction.*strict_instructions"):
            runner.validate_record(record, case, "preflight", "base", "1" * 64, "2" * 64)

    def test_coverage_detects_missing_record_even_if_remaining_record_is_valid(self):
        case, record = fixture()
        train, _ = fixture("1000497", "train")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "test__2825.json").write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing.*train__1000497"):
                runner.scan_records(path, [train, case], "preflight", "base",
                                    "1" * 64, "2" * 64, require_complete=True)

    def test_coverage_rejects_duplicate_record_under_an_extra_filename(self):
        case, record = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ("test__2825.json", "copy.json"):
                (path / name).write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected.*copy.json"):
                runner.scan_records(path, [case], "preflight", "base", "1" * 64, "2" * 64)

    def test_wrong_overlay_bytes_rejected_before_loading_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.safetensors"
            path.write_bytes(b"wrong overlay")
            with self.assertRaisesRegex(ValueError, "overlay file"):
                runner.verify_overlay_file(path)

    def test_wrong_tensor_or_unrequested_parameter_change_rejected(self):
        expected = {"L12": "1" * 64, "L13": "2" * 64, "other": "3" * 64}
        for name in expected:
            with self.subTest(parameter=name):
                with self.assertRaisesRegex(ValueError, name):
                    runner.verify_parameter_hashes({**expected, name: "0" * 64}, expected, "model")

    def test_atomic_save_preserves_published_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            runner.atomic_json(path, {"answer": "original"})
            with self.assertRaises(FileExistsError):
                runner.atomic_json(path, {"answer": "replacement"})
            self.assertEqual(json.loads(path.read_bytes()), {"answer": "original"})
            self.assertEqual(set(Path(directory).iterdir()), {path})

    def test_completion_cannot_claim_valid_coverage_with_wrong_record_hash(self):
        complete = {
            "status": "complete", "stage": "preflight", "condition": "base",
            "protocol_sha256": "1" * 64, "model_audit_sha256": "2" * 64,
            "final_parameter_fingerprint": "3" * 64,
            "cases": 1, "records": [
                {"filename": "test__2825.json", "record_sha256": "4" * 64}
            ],
        }
        complete["complete_sha256"] = digest(complete)
        with self.assertRaisesRegex(ValueError, "completion.*records"):
            runner.check_completion(
                complete, "preflight", "base", "1" * 64,
                {"model_audit_sha256": "2" * 64, "active_parameter_fingerprint": "3" * 64},
                {"test__2825.json": "5" * 64},
            )

    def test_control_hash_map_retains_every_other_base_tensor(self):
        protocol = {"weights": {
            "base_parameter_hashes": {runner.L12: "aa", runner.L13: "bb", "another": "cc"},
            "edited_parameter_hashes": {runner.L12: "xx", runner.L13: "yy"},
        }, "controls": {"conditions": {"columns_random_00": {
            "parameter_hashes": {runner.L12: "nn", runner.L13: "mm", "another": "cc"}
        }}}}
        self.assertEqual(runner.expected_parameter_hashes(protocol, "columns_random_00"),
                         {runner.L12: "nn", runner.L13: "mm", "another": "cc"})

    def test_edited_anchor_requires_old_both_exact_generation(self):
        case, record = fixture()
        record["generation"]["token_ids"][0] = 43
        observed = runner.reproduction(record, case, "edited")
        self.assertIsNotNone(observed)
        self.assertFalse(observed["token_ids"])
        self.assertTrue(observed["response"])

    def test_random_condition_has_no_historical_reproduction_claim(self):
        case, record = fixture()
        self.assertIsNone(runner.reproduction(record, case, "columns_random_00"))

    def test_historical_fixtures_match_exact_sources_and_order(self):
        project = Path(__file__).resolve().parents[1]
        source = project / "middle3_lrp_deepdive_20261203" / "source"
        if not source.is_dir():
            self.skipTest("local historical snapshots are unavailable")
        cases = runner.load_cases(source / "study", source / "pilot")
        self.assertEqual(len(cases), 183)
        self.assertEqual((cases[0]["split"], cases[0]["case_id"]), ("train", "1001622"))
        self.assertEqual((cases[21]["split"], cases[21]["case_id"]), ("test", "1001"))
        self.assertEqual([row["case_id"] for row in runner.stage_cases(cases, "preflight")],
                         ["1000497", "2825"])


if __name__ == "__main__":
    unittest.main()
