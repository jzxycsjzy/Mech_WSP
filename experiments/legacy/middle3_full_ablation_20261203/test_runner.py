import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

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


class IntegrityTests(unittest.TestCase):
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

    def test_layer12_hash_map_retains_layer13_and_every_other_base_tensor(self):
        protocol = {"weights": {
            "base_parameter_hashes": {runner.L12: "aa", runner.L13: "bb", "another": "cc"},
            "edited_parameter_hashes": {runner.L12: "xx", runner.L13: "yy"},
        }}
        self.assertEqual(runner.expected_parameter_hashes(protocol, "L12_only"),
                         {runner.L12: "xx", runner.L13: "bb", "another": "cc"})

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
