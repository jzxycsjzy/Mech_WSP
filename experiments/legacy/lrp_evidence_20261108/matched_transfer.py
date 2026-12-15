"""Post-hoc source-perturbation-matched controls; no target-output tuning."""

import argparse
import copy
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from lrp_editing.agent import EditorResult
from lrp_editing.config import load_config
from lrp_editing.io import append_jsonl, file_hash, write_json
from lrp_editing.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "matched_transfer_study"
CASES = ["1508", "3256"]
PARAMETER = "model.layers.27.mlp.down_proj.weight"


def load(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def prepare():
    source = ROOT / "transfer_study"
    original = load(source / "protocol.json")
    audit = load(source / "final_audit.json")
    assert audit["status"] == "passed"
    norms = audit["perturbation_by_arm"]
    target = norms["lrp_four"]["fixed_source_projection_delta_l2"]
    recipes = {
        arm: {
            "columns": original["columns"][arm],
            "scale": 1
            + (original["scale"] - 1) * target / values["fixed_source_projection_delta_l2"],
        }
        for arm, values in norms.items()
        if arm != "lrp_four"
    }
    STUDY.mkdir(exist_ok=False)
    for folder in ("configs", "hostlogs"):
        (STUDY / folder).mkdir()
    protected = copy.deepcopy(original["protected_hashes"])
    protected[str(source / "protocol.json")] = file_hash(source / "protocol.json")
    protected[str(source / "final_audit.json")] = file_hash(source / "final_audit.json")
    for arm in recipes:
        config = load(source / "configs" / f"{arm}.json")
        config["output_root"] = str(STUDY / "arms" / arm)
        path = STUDY / "configs" / f"{arm}.json"
        write_json(path, config)
        load_config(path)
        protected[str(path)] = file_hash(path)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_ids": CASES,
        "recipes": recipes,
        "target_source_projection_delta_l2": target,
        "source_activations": str(ROOT / "projections/1001/context_activations.npz"),
        "reference_baseline": original["reference_baseline"],
        "base_fingerprint": original["base_fingerprint"],
        "engine_snapshot": original["engine_snapshot"],
        "protected_hashes": protected,
        "setup_script_sha256": file_hash(Path(__file__)),
        "selection": (
            "Adaptive controls added after the initial transfer outcomes and source-perturbation "
            "diagnostics were known. Columns are unchanged; each scalar is computed once as "
            "1 +5 *LRP_source_delta_norm/control_source_delta_norm. No transfer-case tuning."
        ),
        "limitations": (
            "Match only the fixed original source-context projection-output norm, not parameter "
            "norm or target-context effects. The shared perturbation budget is calibrated to "
            "the LRP recipe; these are not independent no-LRP Astra discovery trials."
        ),
    }
    write_json(STUDY / "protocol.json", protocol)
    print(json.dumps({"frozen": str(STUDY), "recipes": recipes, "target_norm": target}))


def check_protocol():
    protocol = load(STUDY / "protocol.json")
    assert protocol["setup_script_sha256"] == file_hash(Path(__file__))
    for path, digest in protocol["protected_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    return protocol


class FixedEditor:
    def __init__(self, recipe):
        self.recipe = recipe

    def run(self, content, tools, transcript):
        append_jsonl(
            transcript, {"event": "fixed_recipe", "protocol": str(STUDY / "protocol.json")}
        )
        for column in self.recipe["columns"]:
            arguments = {
                "name": PARAMETER,
                "operation": "scale",
                "values": self.recipe["scale"],
                "selection": [[0, 1024], [column, column + 1]],
                "reason": "Frozen source-perturbation-matched control; no target-case tuning.",
            }
            append_jsonl(
                transcript,
                {"event": "tool_request", "name": "edit_weight", "arguments": arguments},
            )
            result = tools.dispatch("edit_weight", arguments)
            append_jsonl(
                transcript, {"event": "tool_result", "name": "edit_weight", "result": result}
            )
            if not result["ok"]:
                raise RuntimeError(result["error"])
        assert tools.tool_calls == 4 and tools.forward_passes == 0
        return EditorResult(
            "fixed_recipe_no_search",
            "Source-perturbation-matched deterministic control; no new LLM call.",
            None,
            tools.tool_calls,
            tools.forward_passes,
        )


def find_run(arm):
    paths = list((STUDY / "arms" / arm).glob("*/summary.json"))
    assert len(paths) == 1, (arm, paths)
    return paths[0].parent


def run(arm):
    protocol = check_protocol()
    config = load_config(STUDY / "configs" / f"{arm}.json")
    assert not list(Path(config.output_root).glob("*")), "Do not repeat a frozen control"
    result = Pipeline(config, editor=FixedEditor(protocol["recipes"][arm])).run(case_ids=CASES)
    check_protocol()
    write_json(
        Path(result["run_dir"]) / "fixed_recipe.json",
        {"protocol_sha256": file_hash(STUDY / "protocol.json"), **protocol["recipes"][arm]},
    )
    print(json.dumps({key: result[key] for key in ("run_dir", "candidate", "final")}))


def verify(arm):
    protocol = check_protocol()
    run = find_run(arm)
    destination = run / "verification.json"
    assert not destination.exists(), "Use the existing verification"
    config = replace(
        load_config(run / "config.json"), output_root=str(STUDY / "verification" / arm)
    )
    result = Pipeline(config).run(
        edit=False, case_ids=CASES, checkpoint=run / "checkpoints/candidate"
    )
    fresh = Path(result["run_dir"])
    assert records(fresh / "baseline.jsonl") == records(run / "baseline.jsonl")
    assert records(fresh / "final.jsonl") == records(run / "candidate.jsonl")
    check_protocol()
    write_json(
        destination,
        {
            "fresh_process_run_dir": str(fresh),
            "candidate_sha256": file_hash(run / "candidate.jsonl"),
            "checkpoint_sha256": file_hash(run / "checkpoints/candidate/weights.safetensors"),
            "records_identical": True,
            "base_fingerprint": protocol["base_fingerprint"],
        },
    )
    print(json.dumps({"verified": arm, "run_dir": str(run)}))


def audit():
    protocol = check_protocol()
    with np.load(protocol["source_activations"], allow_pickle=False) as arrays:
        source_input = torch.from_numpy(arrays["model.layers.27.mlp.down_proj.last_input"]).double()
    reference = {row["case_id"]: row for row in records(protocol["reference_baseline"])}
    reviews_path = STUDY / "quality_reviews.json"
    reviews = load(reviews_path)
    outcomes = []
    for arm, recipe in protocol["recipes"].items():
        run = find_run(arm)
        manifest, summary = load(run / "manifest.json"), load(run / "summary.json")
        assert manifest["status"] == "completed" and manifest["case_ids"] == CASES
        assert manifest["base_fingerprint"] == protocol["base_fingerprint"]
        assert manifest["weight_edit_policy"] == "mit_exp8"
        assert load_config(run / "config.json") == load_config(STUDY / "configs" / f"{arm}.json")
        assert summary["editor"]["tool_calls"] == 4 and summary["editor"]["forward_passes"] == 0
        assert summary["editor"]["status"] == "fixed_recipe_no_search"
        assert load(run / "fixed_recipe.json")["protocol_sha256"] == file_hash(
            STUDY / "protocol.json"
        )
        assert records(run / "baseline.jsonl") == [reference[case] for case in CASES]
        source_path = Path(load(run / "config.json")["model"]["name_or_path"]) / "model.safetensors"
        with safe_open(source_path, framework="pt", device="cpu") as source:
            original = source.get_tensor(PARAMETER).float()
        checkpoint = run / "checkpoints/candidate"
        saved = load(checkpoint / "manifest.json")
        assert file_hash(checkpoint / "weights.safetensors") == saved["weights_sha256"]
        tensors = load_file(checkpoint / "weights.safetensors")
        expected = original.clone()
        expected[:, recipe["columns"]] *= recipe["scale"]
        assert list(tensors) == [PARAMETER] and torch.equal(tensors[PARAMETER], expected)
        norm = float(((expected.double() - original.double()) @ source_input).norm())
        relative_error = abs(norm / protocol["target_source_projection_delta_l2"] - 1)
        assert relative_error < 1e-5
        proof = load(run / "verification.json")
        fresh = Path(proof["fresh_process_run_dir"])
        assert proof["records_identical"] and fresh != run
        assert proof["candidate_sha256"] == file_hash(run / "candidate.jsonl")
        assert proof["checkpoint_sha256"] == saved["weights_sha256"]
        assert records(fresh / "final.jsonl") == records(run / "candidate.jsonl")
        assert records(fresh / "baseline.jsonl") == records(run / "baseline.jsonl")
        assert load(fresh / "manifest.json")["base_fingerprint"] == protocol["base_fingerprint"]
        final_saved = load(run / "checkpoints/final/manifest.json")
        assert (
            file_hash(run / "checkpoints/final/weights.safetensors")
            == final_saved["weights_sha256"]
        )
        final = load_file(run / "checkpoints/final/weights.safetensors")
        if summary["accepted"]:
            assert list(final) == [PARAMETER] and torch.equal(final[PARAMETER], expected)
            assert records(run / "final.jsonl") == records(run / "candidate.jsonl")
        else:
            assert not final and records(run / "final.jsonl") == records(run / "baseline.jsonl")
        for row in records(run / "candidate.jsonl"):
            review = reviews[f"{arm}/{row['case_id']}"]
            assert review["candidate_sha256"] == proof["candidate_sha256"]
            assert review["run_dir"] == str(run)
            assert review["strict_prompt"] == row["score"]["strict_prompt"]
            outcomes.append(
                {
                    "arm": arm,
                    "case_id": row["case_id"],
                    "strict_prompt": row["score"]["strict_prompt"],
                    "strict_instructions": row["score"]["strict_instructions"],
                    "scale": recipe["scale"],
                    "parameter_delta_l2": float((expected.double() - original.double()).norm()),
                    "fixed_source_projection_delta_l2": norm,
                    "source_norm_match_relative_error": relative_error,
                    "quality_review": review,
                    "run_dir": str(run),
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
        "editor_calls": 0,
        "candidate_records_reproduced": 4,
        "source_files_unchanged": True,
        "outcomes": outcomes,
    }
    write_json(STUDY / "final_audit.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "outcomes"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "verify", "audit"])
    parser.add_argument("--arm", choices=["activation_four", "random_four"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action in ("run", "verify") and args.arm is None:
        parser.error("--arm is required")
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run(args.arm)
    elif args.action == "verify":
        verify(args.arm)
    else:
        audit()


if __name__ == "__main__":
    main()
