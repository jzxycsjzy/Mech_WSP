"""Freeze and audit evaluation-only transfer across the known no-comma family."""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.io import file_hash, write_json

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "crosscase_study"


def load(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def prepare():
    previous = load(ROOT / "context_study/protocol.json")
    reference = Path(previous["reference_baseline"]) / "baseline.jsonl"
    baseline = {row["case_id"]: row for row in records(reference)}
    config = load(ROOT / "context_study/configs/1001_none.json")
    dataset = Dataset.load(config["data"]["path"])
    cases = sorted(
        [
            row["case_id"]
            for row in baseline.values()
            if "punctuation:no_comma" in row["input"]["instruction_id_list"]
        ],
        key=int,
    )
    assert cases == ["1001", "1300", "1508", "1627", "1944", "3204", "3256"]
    dataset.select(cases)
    sources = {
        "multi_objective": (
            ROOT / "objective_study/arms/projection_packet/1001/20261108T213301Z-5fab1e30"
        ),
        "four_columns": ROOT / "transfer_study/arms/lrp_four/20261108T215432Z-94d5aa9e",
    }
    known = {
        "multi_objective": records(sources["multi_objective"] / "final.jsonl"),
        "four_columns": [
            load(ROOT / "transfer_study/protocol.json")["source_record"],
            *records(sources["four_columns"] / "final.jsonl"),
        ],
    }
    STUDY.mkdir(exist_ok=False)
    (STUDY / "configs").mkdir()
    (STUDY / "hostlogs").mkdir()
    protected = [reference, Path(config["data"]["path"])]
    source_weights = Path(config["model"]["name_or_path"]) / "model.safetensors"
    protected.append(source_weights)
    for arm, source in sources.items():
        checkpoint = source / "checkpoints/final"
        manifest = load(checkpoint / "manifest.json")
        assert file_hash(checkpoint / "weights.safetensors") == manifest["weights_sha256"]
        protected.extend([checkpoint / "manifest.json", checkpoint / "weights.safetensors"])
        current = copy.deepcopy(config)
        current["data"]["edit_case_ids"] = []
        current["editor"].update(model="checkpoint-evaluation-no-agent", context_probes=False)
        current["output_root"] = str(STUDY / "evaluations" / arm)
        path = STUDY / "configs" / f"{arm}.json"
        write_json(path, current)
        load_config(path)
        protected.append(path)
    for filename in previous["engine_hashes"]:
        protected.append(Path(previous["engine_snapshot"]) / "lrp_editing" / filename)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_ids": cases,
        "reference_baseline": str(reference),
        "engine_snapshot": previous["engine_snapshot"],
        "base_fingerprint": load(sources["multi_objective"] / "manifest.json")["base_fingerprint"],
        "checkpoints": {arm: str(source / "checkpoints/final") for arm, source in sources.items()},
        "known_candidate_records_before_panel": known,
        "selection": (
            "All seven no-comma tasks in the already-known21-case cohort. Four candidate "
            "records were already known before this panel; no blind holdout claim. "
            "1627 has contradictory repeat-request/no-comma requirements."
        ),
        "evaluation": (
            "Two fixed checkpoints, one fresh process each, same frozen greedy configuration. "
            "No new editor calls, attribution or parameter search. Each process regenerates "
            "all seven base responses before loading the checkpoint. Report per-instruction "
            "regressions because every baseline prompt already fails at least one check."
        ),
        "protected_hashes": {str(path): file_hash(path) for path in protected},
    }
    write_json(STUDY / "protocol.json", protocol)
    print(
        json.dumps({"frozen": str(STUDY), "cases": cases, "checkpoints": protocol["checkpoints"]})
    )


def audit():
    protocol = load(STUDY / "protocol.json")
    for path, digest in protocol["protected_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    reference = {row["case_id"]: row for row in records(protocol["reference_baseline"])}
    reviews_path = STUDY / "quality_reviews.json"
    reviews = load(reviews_path)
    outcomes = []
    for arm, checkpoint_path in protocol["checkpoints"].items():
        paths = list((STUDY / "evaluations" / arm).glob("*/summary.json"))
        assert len(paths) == 1, (arm, paths)
        run = paths[0].parent
        manifest = load(run / "manifest.json")
        assert manifest["status"] == "completed" and manifest["mode"] == "checkpoint_evaluation"
        assert manifest["base_fingerprint"] == protocol["base_fingerprint"]
        assert manifest["case_ids"] == protocol["case_ids"]
        assert not manifest["accessible_case_ids"] and not manifest["holdout_case_ids"]
        assert load(run / "summary.json")["editor"] is None
        assert load_config(run / "config.json") == load_config(STUDY / "configs" / f"{arm}.json")
        assert records(run / "baseline.jsonl") == [reference[case] for case in protocol["case_ids"]]
        actual = records(run / "final.jsonl")
        assert actual == records(run / "candidate.jsonl")
        by_case = {row["case_id"]: row for row in actual}
        assert list(by_case) == protocol["case_ids"]
        for known in protocol["known_candidate_records_before_panel"][arm]:
            assert by_case[known["case_id"]] == known
        expected = load_file(Path(checkpoint_path) / "weights.safetensors")
        saved = load_file(run / "checkpoints/final/weights.safetensors")
        assert set(expected) == set(saved)
        assert all(torch.equal(value, saved[name]) for name, value in expected.items())
        digest = file_hash(run / "final.jsonl")
        for case_id in protocol["case_ids"]:
            before, after = reference[case_id], by_case[case_id]
            old_flags = before["score"]["strict_instructions"]
            new_flags = after["score"]["strict_instructions"]
            instruction_ids = after["input"]["instruction_id_list"]
            comma_index = instruction_ids.index("punctuation:no_comma")
            regressed = [
                i
                for i, (old, new) in enumerate(zip(old_flags, new_flags, strict=True))
                if old and not new
            ]
            review = reviews.get(f"{arm}/{case_id}")
            if after["score"]["strict_prompt"]:
                assert review is not None, (arm, case_id)
            if review:
                assert review["run_dir"] == str(run)
                assert review["final_record_sha256"] == digest
                assert review["strict_prompt"] == after["score"]["strict_prompt"]
            outcomes.append(
                {
                    "arm": arm,
                    "case_id": case_id,
                    "strict_prompt": after["score"]["strict_prompt"],
                    "before_flags": old_flags,
                    "after_flags": new_flags,
                    "comma_constraint_pass": new_flags[comma_index],
                    "regressed_instruction_indices": regressed,
                    "quality_review": review,
                    "run_dir": str(run),
                    "final_record_sha256": digest,
                    "finish_reason": after["generation"]["finish_reason"],
                    "generated_tokens": after["generation"]["generated_tokens"],
                }
            )
    for path, digest in protocol["protected_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    result = {
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(STUDY / "protocol.json"),
        "audit_script_sha256": file_hash(Path(__file__)),
        "quality_reviews_sha256": file_hash(reviews_path),
        "editor_calls": 0,
        "base_generations": 14,
        "checkpoint_generations": 14,
        "known_candidate_records_reproduced": 4,
        "source_files_unchanged": True,
        "outcomes": outcomes,
    }
    write_json(STUDY / "final_audit.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "outcomes"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "audit"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare() if args.action == "prepare" else audit()


if __name__ == "__main__":
    main()
