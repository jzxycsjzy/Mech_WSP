"""Count actual edited scalar coordinates by replaying recorded edits, without inference."""

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from lrp_editing.io import file_hash

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "parameter_statistics"
SOURCE_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
EDIT_METHODS = {"edit_weight", "project_out", "rank_one_update"}


def load(path):
    return json.loads(Path(path).read_text())


def intervals(indices):
    values = sorted(set(indices))
    result = []
    for value in values:
        if result and result[-1][1] == value:
            result[-1][1] = value + 1
        else:
            result.append([value, value + 1])
    return result


def describe_mask(name, mask, total):
    count = int(mask.sum())
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", name)
    result = {
        "name": name,
        "layer_index_zero_based": int(match[1]) if match else None,
        "module": match[2] if match else name,
        "shape": list(mask.shape),
        "changed_elements": count,
        "percent_of_model": 100 * count / total,
        "percent_of_this_tensor": 100 * count / mask.numel(),
    }
    if mask.ndim == 2:
        rows = mask.any(dim=1).nonzero().flatten().tolist()
        columns = mask.any(dim=0).nonzero().flatten().tolist()
        result["row_intervals"] = intervals(rows)
        result["column_intervals"] = intervals(columns)
        if ".self_attn.o_proj." in name:
            result["query_head_blocks_with_changes"] = sorted({column // 128 for column in columns})
    else:
        result["index_intervals"] = intervals(mask.nonzero().flatten().tolist())
    return result


class Replay:
    def __init__(self, original_loader, aliases=None):
        self.original_loader = original_loader
        self.aliases = aliases or {}
        self.originals = {}
        self.values = {}
        self.ever = {}
        self.snapshots = {"baseline": {}}

    def canonical(self, name):
        return self.aliases.get(name, name)

    def original(self, name):
        if name not in self.originals:
            self.originals[name] = self.original_loader(name)
        return self.originals[name]

    def apply(self, method, arguments):
        name = self.canonical(arguments["name"])
        original = self.original(name)
        if name not in self.values:
            self.values[name] = original.clone()
            if name not in self.ever:
                self.ever[name] = torch.zeros_like(original, dtype=torch.bool)
        value = self.values[name]
        selection = arguments.get("selection")
        index = (
            tuple(slice(start, stop) for start, stop in selection)
            if selection is not None
            else tuple(slice(0, size) for size in value.shape)
        )
        if method == "project_out":
            index = (slice(None), arguments["columns"])
        previous = value[index].float().clone()
        if method == "edit_weight":
            operand = torch.as_tensor(arguments["values"], dtype=torch.float32)
            operation = arguments["operation"]
            if operation == "set":
                candidate = operand.expand_as(previous).clone()
            elif operation == "add":
                candidate = previous + operand
            elif operation == "scale":
                candidate = previous * operand
            else:
                raise ValueError(operation)
        elif method == "project_out":
            direction = torch.as_tensor(arguments["direction"], dtype=torch.float32)
            direction = direction / torch.linalg.vector_norm(direction)
            candidate = previous - (
                arguments["strength"] * direction[:, None] * (direction @ previous)[None, :]
            )
        elif method == "rank_one_update":
            left = torch.as_tensor(arguments["left"], dtype=torch.float32)
            right = torch.as_tensor(arguments["right"], dtype=torch.float32)
            candidate = previous + arguments["strength"] * torch.outer(left, right)
        else:
            raise ValueError(method)
        assert candidate.shape == previous.shape and candidate.isfinite().all()
        changed = previous != candidate
        self.ever[name][index] |= changed
        value[index] = candidate
        return {
            "changed_elements": int(changed.sum()),
            "delta_l2": float((candidate.double() - previous.double()).norm()),
        }

    def reset(self, name=None):
        if name is None:
            self.values.clear()
        else:
            self.values.pop(self.canonical(name), None)

    def current(self):
        return {
            name: value
            for name, value in self.values.items()
            if not torch.equal(value, self.original(name))
        }

    def save(self, checkpoint_id):
        assert checkpoint_id not in self.snapshots
        self.snapshots[checkpoint_id] = {
            name: value.clone() for name, value in self.current().items()
        }

    def restore(self, checkpoint_id):
        self.values = {name: value.clone() for name, value in self.snapshots[checkpoint_id].items()}


def trial_definitions():
    provenance = load(ROOT / "editor_runtime_provenance.json")
    trials = []
    for study, directory in provenance["study_roots"].items():
        for row in load(Path(directory) / "results.json")["runs"]:
            trials.append(
                {
                    "study": study,
                    "case_id": row["case_id"],
                    "arm": row["arm"],
                    "condition": (
                        "w_o_evidence" if row["arm"] in {"none", "context_only"} else "w_evidence"
                    ),
                    "cohort": "current_30",
                    "explicit_astra": True,
                    "run_dir": row["run_dir"],
                }
            )
    historical = ROOT.parent / "mit_prompt_no_lrp_20261108"
    explicit = set(load(historical / "editor_runtime_provenance.json")["explicitly_launched_cases"])
    for row in load(historical / "results.json")["cases"]:
        trials.append(
            {
                "study": "historical-mit",
                "case_id": row["case_id"],
                "arm": "no_xai",
                "condition": "w_o_evidence",
                "cohort": "historical_21",
                "explicit_astra": row["case_id"] in explicit,
                "run_dir": row["no_xai"]["run_dir"],
            }
        )
    paths = list((ROOT / "transfer_study/arms/lrp_four").glob("*/summary.json"))
    assert len(paths) == 1
    trials.append(
        {
            "study": "fixed-transfer",
            "case_id": "1508+3256",
            "arm": "lrp_four",
            "condition": "derived_lrp_recipe",
            "cohort": "fixed_recipe_not_new_astra_search",
            "explicit_astra": False,
            "run_dir": str(paths[0].parent),
        }
    )
    assert len(trials) == 52
    return trials


def group_labels(trial):
    if trial["cohort"] == "current_30":
        return [
            f"current_30/{trial['condition']}",
            f"{trial['study']}/{trial['condition']}",
        ]
    if trial["cohort"] == "historical_21":
        return [
            "historical_21/all",
            (
                "historical_21/explicit_astra_15"
                if trial["explicit_astra"]
                else "historical_21/unverified_model_6"
            ),
        ]
    return []


def inspect_trial(trial, original, aliases, architecture, base_fingerprint, total, bind):
    run = Path(trial["run_dir"])
    replay = Replay(original, aliases)
    for filename in ("agent.jsonl", "edits.jsonl", "config.json", "manifest.json", "summary.json"):
        bind(run / filename)
    assert load(run / "manifest.json")["base_fingerprint"] == base_fingerprint
    config = load(run / "config.json")
    assert config["model"]["dtype"] == "float32" and config["model"]["device"] == "cpu"
    recorded = {
        row["revision"]: row
        for row in map(json.loads, (run / "edits.jsonl").read_text().splitlines())
        if "changed_elements" in row
    }
    observed_revisions = set()
    proofs = {"checkpoints_compared": 0, "pruned_checkpoints": [], "successful_edit_requests": 0}
    operations, rejected, pending = [], [], None

    def compare_checkpoint(path, expected):
        metadata = load(path / "manifest.json")
        bind(path / "manifest.json")
        assert metadata["architecture"] == architecture
        assert metadata["aliases"] == aliases
        assert metadata["base_fingerprint"] == base_fingerprint
        assert set(expected) == set(metadata["edited_weights"])
        weight_file = path / "weights.safetensors"
        if not weight_file.exists():
            pruning = load(path / "pruning_record.json")
            bind(path / "pruning_record.json")
            assert pruning["status"] == "deleted"
            assert pruning["sha256"] == metadata["weights_sha256"]
            proofs["pruned_checkpoints"].append(str(path))
            return
        assert bind(weight_file) == metadata["weights_sha256"]
        actual = load_file(weight_file)
        assert set(actual) == set(expected)
        for name in actual:
            assert torch.equal(actual[name], expected[name]), (str(path), name)
        proofs["checkpoints_compared"] += 1

    compare_checkpoint(run / "checkpoints/baseline", {})
    for line_number, line in enumerate((run / "agent.jsonl").read_text().splitlines(), 1):
        event = json.loads(line)
        if event.get("event") == "tool_request":
            assert pending is None
            pending = event, line_number
        elif event.get("event") == "tool_result":
            assert pending is not None
            request, request_line = pending
            pending = None
            method, arguments = request["name"], request["arguments"]
            assert event["name"] == method
            response = event["result"]
            if not response["ok"]:
                if method in EDIT_METHODS:
                    rejected.append(
                        {"method": method, "request_line": request_line, "error": response["error"]}
                    )
                continue
            result = response["result"]
            if method in EDIT_METHODS:
                computed = replay.apply(method, arguments)
                assert computed["changed_elements"] == result["changed_elements"], (
                    str(run),
                    request_line,
                    computed,
                    result,
                )
                proofs["successful_edit_requests"] += 1
                if computed["changed_elements"]:
                    assert math.isclose(
                        computed["delta_l2"], result["delta_l2"], rel_tol=1e-12, abs_tol=1e-12
                    ), (str(run), request_line, computed, result)
                    assert recorded[result["revision"]] == result
                    observed_revisions.add(result["revision"])
                item = {
                    "method": method,
                    "name": replay.canonical(arguments["name"]),
                    "request_line": request_line,
                    "changed_elements_in_this_operation": computed["changed_elements"],
                }
                if "columns" in arguments:
                    item["column_intervals"] = intervals(arguments["columns"])
                else:
                    item["selection"] = arguments.get("selection")
                for key in ("operation", "strength"):
                    if key in arguments:
                        item[key] = arguments[key]
                if isinstance(arguments.get("values"), (int, float)):
                    item["scalar_value"] = arguments["values"]
                operations.append(item)
            elif method == "reset_weights":
                replay.reset(arguments.get("name"))
            elif method == "save_checkpoint":
                checkpoint = arguments["checkpoint_id"]
                replay.save(checkpoint)
                compare_checkpoint(run / "checkpoints" / checkpoint, replay.current())
            elif method == "restore_checkpoint":
                replay.restore(arguments["checkpoint_id"])
    assert pending is None
    assert observed_revisions == set(recorded), str(run)
    compare_checkpoint(run / "checkpoints/candidate", replay.current())
    if not load(run / "summary.json")["accepted"]:
        replay.reset()
    compare_checkpoint(run / "checkpoints/final", replay.current())
    ever = {name: mask for name, mask in replay.ever.items() if mask.any()}
    final = {name: value != original(name) for name, value in replay.current().items()}
    identifier = f"{trial['study']}__{trial['arm']}__{trial['case_id']}"
    mask_path = OUTPUT / "masks" / f"{identifier}.npz"
    np.savez_compressed(
        mask_path,
        **{
            f"{stage}__{name}": mask.numpy()
            for stage, masks in (("ever", ever), ("final", final))
            for name, mask in masks.items()
        },
    )
    result = {
        **trial,
        "ever_changed_elements": sum(int(mask.sum()) for mask in ever.values()),
        "final_changed_elements": sum(int(mask.sum()) for mask in final.values()),
        "ever_parameters": [
            describe_mask(name, mask, total) for name, mask in sorted(ever.items())
        ],
        "final_parameters": [
            describe_mask(name, mask, total) for name, mask in sorted(final.items())
        ],
        "successful_operations": operations,
        "rejected_edit_requests": rejected,
        "proofs": proofs,
        "mask_file": str(mask_path),
        "mask_sha256": file_hash(mask_path),
    }
    for stage in ("ever", "final"):
        result[f"{stage}_percent_of_model"] = 100 * result[f"{stage}_changed_elements"] / total
    return result, ever, final


def merge_masks(destination, source):
    for name, mask in source.items():
        if name not in destination:
            destination[name] = mask.clone()
        else:
            destination[name] |= mask


def summarize_groups(groups, total):
    output = {}
    for label, group in sorted(groups.items()):
        members = group["members"]
        result = {
            "trials": len(members),
            "trials_with_final_changes": sum(row["final_changed_elements"] > 0 for row in members),
        }
        for stage in ("ever", "final"):
            masks = group[stage]
            count = sum(int(mask.sum()) for mask in masks.values())
            numbers = [row[f"{stage}_changed_elements"] for row in members]
            result[stage] = {
                "union_changed_elements": count,
                "union_percent_of_model": 100 * count / total,
                "per_trial_min_elements": min(numbers),
                "per_trial_max_elements": max(numbers),
                "per_trial_mean_elements": sum(numbers) / len(numbers),
                "parameters": [
                    describe_mask(name, mask, total) for name, mask in sorted(masks.items())
                ],
            }
        output[label] = result
    return output


def write_tables(trials):
    fields = [
        "cohort",
        "study",
        "case_id",
        "arm",
        "condition",
        "explicit_astra",
        "ever_changed_elements",
        "ever_percent_of_model",
        "final_changed_elements",
        "final_percent_of_model",
        "run_dir",
    ]
    with (OUTPUT / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    fields = [
        "study",
        "case_id",
        "arm",
        "condition",
        "stage",
        "name",
        "layer_index_zero_based",
        "module",
        "shape",
        "changed_elements",
        "percent_of_model",
        "percent_of_this_tensor",
        "row_intervals",
        "column_intervals",
        "index_intervals",
        "query_head_blocks_with_changes",
    ]
    with (OUTPUT / "parameters.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for trial in trials:
            for stage in ("ever", "final"):
                for parameter in trial[f"{stage}_parameters"]:
                    row = {
                        **{key: trial[key] for key in ("study", "case_id", "arm", "condition")},
                        "stage": stage,
                        **parameter,
                    }
                    writer.writerow(
                        {
                            key: json.dumps(value) if isinstance(value, list) else value
                            for key, value in row.items()
                        }
                    )


def main():
    torch.set_num_threads(4)
    (OUTPUT / "masks").mkdir(parents=True, exist_ok=True)
    definitions = trial_definitions()
    first = Path(definitions[0]["run_dir"])
    manifest = load(first / "checkpoints/baseline/manifest.json")
    architecture, aliases = manifest["architecture"], manifest["aliases"]
    total = sum(math.prod(value["shape"]) for value in architecture.values())
    assert total == 596049920 and aliases["lm_head.weight"] == "model.embed_tokens.weight"
    source_path = Path(load(first / "config.json")["model"]["name_or_path"]) / "model.safetensors"
    inputs = {}

    def bind(path):
        path = str(Path(path).resolve())
        digest = file_hash(Path(path))
        if path in inputs:
            assert inputs[path] == digest, path
        inputs[path] = digest
        return digest

    assert bind(source_path) == SOURCE_SHA256
    for path in (
        ROOT / "editor_runtime_provenance.json",
        ROOT.parent / "mit_prompt_no_lrp_20261108/editor_runtime_provenance.json",
        ROOT / "transfer_study/protocol.json",
    ):
        bind(path)
    trials, groups, cache = [], {}, {}
    with safe_open(source_path, framework="pt", device="cpu") as source:
        assert set(source.keys()) == set(aliases)
        for alias, canonical in aliases.items():
            if alias != canonical:
                assert torch.equal(source.get_tensor(alias), source.get_tensor(canonical))
        for name, metadata in architecture.items():
            assert source.get_slice(name).get_shape() == metadata["shape"]
            assert metadata["dtype"] == "torch.float32"

        def original(name):
            if name not in cache:
                cache[name] = source.get_tensor(name).float()
            return cache[name]

        for definition in definitions:
            result, ever, final = inspect_trial(
                definition,
                original,
                aliases,
                architecture,
                manifest["base_fingerprint"],
                total,
                bind,
            )
            trials.append(result)
            for label in group_labels(definition):
                group = groups.setdefault(label, {"members": [], "ever": {}, "final": {}})
                group["members"].append(result)
                merge_masks(group["ever"], ever)
                merge_masks(group["final"], final)
            print(
                json.dumps(
                    {
                        key: result[key]
                        for key in (
                            "study",
                            "case_id",
                            "arm",
                            "ever_changed_elements",
                            "final_changed_elements",
                        )
                    }
                ),
                flush=True,
            )
    assert bind(source_path) == SOURCE_SHA256
    for path, digest in inputs.items():
        assert file_hash(Path(path)) == digest, path
    for row in trials:
        assert file_hash(Path(row["mask_file"])) == row["mask_sha256"]
    write_tables(trials)
    artifact = {
        "schema": "parameter-edit-statistics.v1",
        "status": "passed",
        "source_weights_path": str(source_path),
        "source_weights_sha256": SOURCE_SHA256,
        "total_unique_scalar_parameters": total,
        "canonical_parameter_tensors": len(architecture),
        "tied_aliases": {key: value for key, value in aliases.items() if key != value},
        "script_sha256": file_hash(Path(__file__)),
        "input_file_hashes": inputs,
        "groups": summarize_groups(groups, total),
        "trials": trials,
        "csv_hashes": {name: file_hash(OUTPUT / name) for name in ("trials.csv", "parameters.csv")},
        "definitions": {
            "ever": (
                "Union of scalar coordinates whose float32 values actually changed in a successful "
                "recorded edit. Repeated edits count once; resets/restores do not erase history. "
                "Failed requests, pure reads and numerically unchanged elements do not count."
            ),
            "final": (
                "Exact scalar inequality between the saved final tensor and original float32 base."
            ),
            "groups": (
                "Within each named group, union matching base coordinates across independent "
                "trials. "
                "This is not one combined edited model and is not the sum of edit-operation sizes."
            ),
            "coordinates": (
                "Layers, heads, rows and columns are zero-based; intervals are [start,stop). "
                "Row/column lists describe marginals, not an assertion that their Cartesian "
                "product changed. Per-trial NPZ boolean masks give exact changed coordinates."
            ),
            "conditions": (
                "Current w/o: none and context_only; current w/: raw_graph, token_packet and "
                "projection_packet. This labels supplied evidence, not proof it was used. "
                "Historical controls and the fixed transferred recipe are reported separately."
            ),
            "validation": (
                "Replay each successful edit with the recorded float32 arithmetic; check its "
                "changed-element count and delta norm against both tool results and edit journal. "
                "Compare available saved, candidate and final tensors exactly. "
                "No model generation, new editor search, or source-weight write."
            ),
        },
        "totals": {
            "current_astra_trials": sum(row["cohort"] == "current_30" for row in trials),
            "historical_trials": sum(row["cohort"] == "historical_21" for row in trials),
            "fixed_recipes": sum(
                row["cohort"] == "fixed_recipe_not_new_astra_search" for row in trials
            ),
            "successful_edit_requests_replayed": sum(
                row["proofs"]["successful_edit_requests"] for row in trials
            ),
            "checkpoints_compared": sum(row["proofs"]["checkpoints_compared"] for row in trials),
            "pruned_checkpoints": sum(len(row["proofs"]["pruned_checkpoints"]) for row in trials),
            "current_condition_counts": dict(
                Counter(row["condition"] for row in trials if row["cohort"] == "current_30")
            ),
        },
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": artifact["status"], **artifact["totals"]}), flush=True)


if __name__ == "__main__":
    main()
