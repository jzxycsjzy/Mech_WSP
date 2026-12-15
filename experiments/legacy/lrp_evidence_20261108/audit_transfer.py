"""Reproduce and audit the frozen sparse-transfer candidates."""

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from fixed_transfer import STUDY, check_protocol, load, records
from safetensors import safe_open
from safetensors.torch import load_file

from lrp_editing.config import load_config
from lrp_editing.io import file_hash, write_json
from lrp_editing.pipeline import Pipeline


def find_run(arm):
    paths = list((STUDY / "arms" / arm).glob("*/summary.json"))
    assert len(paths) == 1, (arm, paths)
    return paths[0].parent


def verify(arm):
    protocol = check_protocol()
    run = find_run(arm)
    destination = run / "verification.json"
    if destination.exists():
        return load(destination)
    config = load_config(run / "config.json")
    config = replace(config, output_root=str(STUDY / "verification" / arm))
    result = Pipeline(config).run(
        edit=False, case_ids=protocol["case_ids"], checkpoint=run / "checkpoints/candidate"
    )
    fresh = Path(result["run_dir"])
    assert records(fresh / "baseline.jsonl") == records(run / "baseline.jsonl")
    assert records(fresh / "final.jsonl") == records(run / "candidate.jsonl")
    proof = {
        "fresh_process_run_dir": str(fresh),
        "records_identical": True,
        "candidate_sha256": file_hash(run / "candidate.jsonl"),
        "checkpoint_sha256": file_hash(run / "checkpoints/candidate/weights.safetensors"),
        "source_replay": None,
    }
    if arm == "lrp_four":
        source_config = replace(config, output_root=str(STUDY / "source_replay"))
        source_result = Pipeline(source_config).run(
            edit=False, case_ids=["1001"], checkpoint=run / "checkpoints/candidate"
        )
        replay = Path(source_result["run_dir"])
        assert records(replay / "final.jsonl") == [protocol["source_record"]]
        proof["source_replay"] = {
            "run_dir": str(replay),
            "exact_source_record": True,
            "final_sha256": file_hash(replay / "final.jsonl"),
        }
    check_protocol()
    write_json(destination, proof)
    return proof


def audit():
    protocol = check_protocol()
    reviews_path = STUDY / "quality_reviews.json"
    reviews = load(reviews_path)
    reference = {row["case_id"]: row for row in records(protocol["reference_baseline"])}
    cells, perturbations = [], {}
    with np.load(
        STUDY.parent / "projections/1001/context_activations.npz", allow_pickle=False
    ) as arrays:
        source_input = torch.from_numpy(arrays["model.layers.27.mlp.down_proj.last_input"]).double()
    assert source_input.shape == (3072,) and source_input.isfinite().all()
    for arm, columns in protocol["columns"].items():
        run = find_run(arm)
        config = load(run / "config.json")
        manifest = load(run / "manifest.json")
        summary = load(run / "summary.json")
        assert manifest["status"] == "completed"
        assert manifest["case_ids"] == protocol["case_ids"]
        assert manifest["base_fingerprint"] == protocol["base_fingerprint"]
        assert manifest["weight_edit_policy"] == "mit_exp8"
        assert load_config(run / "config.json") == load_config(STUDY / "configs" / f"{arm}.json")
        assert summary["editor"]["tool_calls"] == 4
        assert summary["editor"]["forward_passes"] == 0
        assert summary["editor"]["status"] == "fixed_recipe_no_search"
        assert load(run / "fixed_recipe.json")["protocol_sha256"] == file_hash(
            STUDY / "protocol.json"
        )
        assert records(run / "baseline.jsonl") == [reference[case] for case in protocol["case_ids"]]
        checkpoint = run / "checkpoints/candidate"
        saved = load(checkpoint / "manifest.json")
        assert file_hash(checkpoint / "weights.safetensors") == saved["weights_sha256"]
        candidate = load_file(checkpoint / "weights.safetensors", device="cpu")
        assert list(candidate) == [protocol["parameter"]]
        source_weights = Path(config["model"]["name_or_path"]) / "model.safetensors"
        with safe_open(source_weights, framework="pt", device="cpu") as source:
            original = source.get_tensor(protocol["parameter"]).float()
        expected = original.clone()
        expected[:, columns] *= protocol["scale"]
        assert torch.equal(candidate[protocol["parameter"]], expected), arm
        changed = int((expected != original).sum())
        assert changed <= protocol["changed_elements_per_recipe"]
        delta = candidate[protocol["parameter"]].double() - original.double()
        original_output_norm = float((original.double() @ source_input).norm())
        output_delta_norm = float((delta @ source_input).norm())
        perturbations[arm] = {
            "parameter_delta_l2": float(delta.norm()),
            "selected_source_input_l2": float(source_input[columns].norm()),
            "fixed_source_projection_delta_l2": output_delta_norm,
            "original_source_projection_l2": original_output_norm,
            "fixed_source_relative_projection_delta": output_delta_norm / original_output_norm,
        }
        final_checkpoint = run / "checkpoints/final"
        final_saved = load(final_checkpoint / "manifest.json")
        assert file_hash(final_checkpoint / "weights.safetensors") == final_saved["weights_sha256"]
        final = load_file(final_checkpoint / "weights.safetensors", device="cpu")
        if summary["accepted"]:
            assert list(final) == [protocol["parameter"]]
            assert torch.equal(final[protocol["parameter"]], expected)
            assert records(run / "final.jsonl") == records(run / "candidate.jsonl")
        else:
            assert not final
            assert records(run / "final.jsonl") == records(run / "baseline.jsonl")
        proof = load(run / "verification.json")
        fresh = Path(proof["fresh_process_run_dir"])
        assert fresh != run and proof["records_identical"]
        assert proof["candidate_sha256"] == file_hash(run / "candidate.jsonl")
        assert proof["checkpoint_sha256"] == saved["weights_sha256"]
        assert load(fresh / "manifest.json")["base_fingerprint"] == protocol["base_fingerprint"]
        assert records(fresh / "final.jsonl") == records(run / "candidate.jsonl")
        assert records(fresh / "baseline.jsonl") == records(run / "baseline.jsonl")
        if arm == "lrp_four":
            replay = Path(proof["source_replay"]["run_dir"])
            assert records(replay / "final.jsonl") == [protocol["source_record"]]
        for row in records(run / "candidate.jsonl"):
            review = reviews[arm][row["case_id"]]
            assert review["candidate_sha256"] == proof["candidate_sha256"]
            assert review["run_dir"] == str(run)
            assert review["strict_prompt"] == row["score"]["strict_prompt"]
            cells.append(
                {
                    "arm": arm,
                    "case_id": row["case_id"],
                    "strict_prompt": row["score"]["strict_prompt"],
                    "strict_instructions": row["score"]["strict_instructions"],
                    "quality_review": review,
                    "changed_elements": changed,
                    "run_dir": str(run),
                    "checkpoint_sha256": saved["weights_sha256"],
                    "verification": proof,
                }
            )
    check_protocol()
    result = {
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(STUDY / "protocol.json"),
        "audit_script_sha256": file_hash(Path(__file__)),
        "quality_reviews_sha256": file_hash(reviews_path),
        "cells": cells,
        "new_llm_trials": 0,
        "recipe_processes": 3,
        "target_records_reproduced": 6,
        "source_recipe_reproduced": True,
        "source_files_unchanged": True,
        "perturbation_by_arm": perturbations,
        "perturbation_scope": (
            "Post-hoc linear projection changes at the fixed original case1001 comma context, "
            "not end-to-end effects on edited generation trajectories. Equal column counts "
            "and scaling factors do not imply norm-matched interventions."
        ),
    }
    write_json(STUDY / "final_audit.json", result)
    return {key: value for key, value in result.items() if key != "cells"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["verify", "audit"])
    parser.add_argument("--arm", choices=["lrp_four", "activation_four", "random_four"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "verify" and args.arm is None:
        parser.error("--arm is required for verification")
    print(json.dumps(verify(args.arm) if args.action == "verify" else audit()))


if __name__ == "__main__":
    main()
