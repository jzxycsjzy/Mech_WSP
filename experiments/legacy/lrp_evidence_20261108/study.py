"""Prepare and audit matched evidence-presentation arms with independent editors."""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from lrp_editing.batch_experiment import completed_run, describe_run
from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.evidence import build_packet
from lrp_editing.io import file_hash, write_json
from lrp_editing.prompts import system_prompt

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CONTROL = PROJECT / "runs/mit_prompt_no_lrp_20261108"
PREVIOUS = PROJECT / "runs/attribution21_20261107"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"Expected one record: {path}")
    return rows[0]


def prepare():
    if (ROOT / "protocol.json").exists():
        raise FileExistsError("Study is already frozen")
    cases = ["3272", "1012", "1944"]
    arms = ["none", "raw_graph", "token_packet", "projection_packet"]
    control = load(CONTROL / "protocol.json")
    base = copy.deepcopy(control["base_config"])
    base["editor"]["prompt_template"] = "mit_exp8_evidence"
    base["editor"]["reasoning_effort"] = None
    dataset = Dataset.load(base["data"]["path"])
    baseline_run = Path(control["reused_reference_baseline"])
    baseline = {
        row["case_id"]: row
        for row in map(json.loads, (baseline_run / "baseline.jsonl").read_text().splitlines())
    }
    for folder in ("configs", "sessions", "hostlogs", "artifacts"):
        (ROOT / folder).mkdir(exist_ok=True)
    for case_id in cases:
        case = dataset.select([case_id])[0]
        old = PREVIOUS / "attributions" / case_id
        entry = load(old / "index.json")[case_id]
        graph = old / entry["graph"]
        expected = load(old / "manifest.json")["files"][graph.name]["sha256"]
        if file_hash(graph) != expected:
            raise ValueError(f"Original graph checksum mismatch: {case_id}")
        if entry["case_fingerprint"] != case.fingerprint:
            raise ValueError(f"Case fingerprint mismatch: {case_id}")
        if entry["raw_response"] != baseline[case_id]["generation"]["raw_response"]:
            raise ValueError(f"Original response mismatch: {case_id}")
        for arm in arms:
            config = copy.deepcopy(base)
            config["data"]["edit_case_ids"] = [case_id]
            config["output_root"] = str(ROOT / "arms" / arm / case_id)
            config["attribution"] = {"mode": "skip", "artifact_dir": None, "include_images": False}
            if arm != "none":
                directory = ROOT / "artifacts" / arm / case_id
                directory.mkdir(parents=True)
                if arm == "raw_graph":
                    artifact = directory / "attribution_graph.json"
                    shutil.copyfile(graph, artifact)
                    if file_hash(artifact) != expected:
                        raise ValueError("Graph copy checksum mismatch")
                else:
                    projection = (
                        ROOT / "projections" / case_id if arm == "projection_packet" else None
                    )
                    packet = build_packet(graph, projection)
                    artifact = directory / "evidence_packet.json"
                    write_json(artifact, packet)
                    if artifact.stat().st_size > 100_000:
                        raise ValueError("Evidence packet is too large to inline")
                write_json(
                    directory / "index.json",
                    {case_id: {**entry, "graph": artifact.name}},
                )
                config["attribution"].update(mode="artifacts", artifact_dir=str(directory))
            path = ROOT / "configs" / f"{case_id}_{arm}.json"
            write_json(path, config)
            load_config(path)
    snapshot = ROOT / "engine_snapshot" / "lrp_editing"
    snapshot.mkdir(parents=True)
    for path in (PROJECT / "src/lrp_editing").glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    shutil.copytree(PROJECT / "src/lrp_editing/templates", snapshot / "templates")
    config = load_config(ROOT / "configs" / "3272_none.json")
    (ROOT / "system_prompt.txt").write_text(system_prompt(config.editor), encoding="utf-8")
    write_json(ROOT / "quality_reviews.json", {})
    write_json(
        ROOT / "protocol.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "deadline_utc": "2026-11-09T01:35:10.452+00:00",
            "case_ids": cases,
            "arms": arms,
            "base_config": base,
            "reference_baseline": str(baseline_run),
            "engine_snapshot": str(snapshot.parent),
            "engine_hashes": {
                str(path.relative_to(snapshot)): file_hash(path)
                for path in sorted(snapshot.rglob("*"))
                if path.is_file()
            },
            "system_prompt_sha256": file_hash(ROOT / "system_prompt.txt"),
            "editor_launch_model": "gpt-6-astra",
            "editor_reasoning_effort_override": None,
            "budgets": {"tools": 100, "forwards": 10},
            "selection": (
                "Focused difficult cases selected from the previous 21-case study, before "
                "these matched arms run; not a random representative sample."
            ),
            "comparison": (
                "Independent fresh-base arms, identical system prompt/tools/edit policy/budgets. "
                "none: no evidence; raw_graph: complete token-block graph; token_packet: selected "
                "view of the same graph; projection_packet: same view plus neuron/head LRP. "
                "Offline evidence extraction cost is additional and recorded separately."
            ),
            "quality": (
                "Report raw retained strict passes, ever-passing search candidates, and explicit "
                "run-bound quality rejections separately. Not a blind semantic evaluation."
            ),
        },
    )
    print(json.dumps({"cases": cases, "arms": arms, "engine_snapshot": str(snapshot.parent)}))


def collect():
    protocol = load(ROOT / "protocol.json")
    reviews = load(ROOT / "quality_reviews.json")
    baseline = {
        row["case_id"]: row
        for row in map(
            json.loads,
            (Path(protocol["reference_baseline"]) / "baseline.jsonl").read_text().splitlines(),
        )
    }
    rows = []
    for case_id in protocol["case_ids"]:
        for arm in protocol["arms"]:
            run = completed_run(ROOT / "arms" / arm / case_id)
            if run is None:
                continue
            result = describe_run(run, case_id)
            if record(run / "baseline.jsonl") != baseline[case_id]:
                raise ValueError(f"Baseline differs: {case_id}/{arm}")
            manifest = load(run / "manifest.json")
            if manifest["editor_prompt_sha256"] != protocol["system_prompt_sha256"]:
                raise ValueError("Matched system prompt differs")
            if result["tool_calls"] > 100 or result["forward_passes"] > 10:
                raise ValueError("Editor budget exceeded")
            review = reviews.get(f"{case_id}/{arm}")
            if review and Path(review["run_dir"]).resolve() != run.resolve():
                raise ValueError("Quality review is not bound to this run")
            result.update(
                case_id=case_id,
                arm=arm,
                quality_review=review,
                not_quality_rejected=result["strict"]
                and not (review and review["decision"] == "rejected"),
                verified=(run / "verification.json").exists(),
            )
            rows.append(result)
    counts = {}
    for arm in protocol["arms"]:
        subset = [row for row in rows if row["arm"] == arm]
        counts[arm] = {
            "completed": len(subset),
            "retained_strict": sum(row["strict"] for row in subset),
            "ever_strict": sum(row["ever_strict_pass"] for row in subset),
            "not_quality_rejected": sum(row["not_quality_rejected"] for row in subset),
            "verified_strict": sum(row["strict"] and row["verified"] for row in subset),
        }
    result = {"counts": counts, "runs": rows}
    write_json(ROOT / "results.json", result)
    return result


def verify(case_id, arm):
    protocol = load(ROOT / "protocol.json")
    result = next(
        row for row in collect()["runs"] if row["case_id"] == case_id and row["arm"] == arm
    )
    if not result["strict"]:
        raise ValueError("Only retained strict passes require checkpoint reproduction")
    run = Path(result["run_dir"])
    output = ROOT / "verification" / arm / case_id
    fresh = completed_run(output)
    if fresh is None:
        config = load(run / "config.json")
        config["output_root"] = str(output)
        path = ROOT / "verification_configs" / f"{case_id}_{arm}.json"
        write_json(path, config)
        output.mkdir(parents=True, exist_ok=True)
        environment = dict(
            os.environ,
            PYTHONPATH=protocol["engine_snapshot"],
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        with (output / "process.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lrp_editing.cli",
                    "evaluate",
                    "--config",
                    str(path),
                    "--checkpoint",
                    str(run / "checkpoints/final"),
                    "--case-id",
                    case_id,
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        fresh = completed_run(output)
    if fresh is None:
        raise ValueError("Checkpoint reproduction did not complete")
    for filename in ("baseline.jsonl", "candidate.jsonl", "final.jsonl"):
        expected = "baseline.jsonl" if filename == "baseline.jsonl" else "final.jsonl"
        if record(fresh / filename) != record(run / expected):
            raise ValueError(f"Checkpoint reproduction differs: {filename}")
    proof = {"fresh_process_run_dir": str(fresh), "records_identical": True}
    write_json(run / "verification.json", proof)
    return proof


def audit(allow_incomplete=False):
    from safetensors import safe_open
    from safetensors.torch import load_file

    from lrp_editing.weights import tensor_hash

    protocol = load(ROOT / "protocol.json")
    before = load(CONTROL / "source_integrity_before.json")
    results = collect()
    expected_cells = len(protocol["case_ids"]) * len(protocol["arms"])
    complete = len(results["runs"]) == expected_cells
    if not complete and not allow_incomplete:
        raise ValueError(f"Only {len(results['runs'])}/{expected_cells} cells are complete")
    checked = {}

    def check_hash(path, expected):
        path = Path(path).resolve()
        if path not in checked:
            checked[path] = file_hash(path)
        if checked[path] != expected:
            raise ValueError(f"Checksum mismatch: {path}")

    for path, digest in before["hashes"].items():
        check_hash(path, digest)
    for filename, digest in protocol["engine_hashes"].items():
        check_hash(Path(protocol["engine_snapshot"]) / "lrp_editing" / filename, digest)
    check_hash(ROOT / "system_prompt.txt", protocol["system_prompt_sha256"])
    if "transport_sha256" in protocol:
        check_hash(ROOT / "editor_protocol.txt", protocol["transport_sha256"])
    source_directory = Path(before["model_directory"]).resolve()
    source_weights = source_directory / "model.safetensors"
    reference = {
        row["case_id"]: row
        for row in map(
            json.loads,
            (Path(protocol["reference_baseline"]) / "baseline.jsonl").read_text().splitlines(),
        )
    }

    def check_run(run, case_id):
        manifest, config = load(run / "manifest.json"), load(run / "config.json")
        assert run.resolve().is_relative_to(ROOT.resolve()), run
        assert not run.resolve().is_relative_to(source_directory), run
        assert manifest["status"] == "completed", run
        assert manifest["base_fingerprint"] == before["expected_base_fingerprint"], run
        assert manifest["case_ids"] == [case_id], run
        assert manifest["holdout_case_ids"] == [], run
        assert manifest["weight_edit_policy"] == "mit_exp8", run
        assert manifest["editor_prompt_template"] == "mit_exp8_evidence", run
        assert manifest["editor_prompt_sha256"] == protocol["system_prompt_sha256"], run
        assert manifest["generation"] == protocol["base_config"]["generation"], run
        check_hash(run / "system_prompt.txt", protocol["system_prompt_sha256"])
        for section in ("model", "editor", "weights", "generation"):
            assert config[section] == protocol["base_config"][section], (run, section)
        assert record(run / "baseline.jsonl") == reference[case_id], run
        return manifest, config

    cells = []
    with safe_open(source_weights, framework="pt", device="cpu") as source:
        for row in results["runs"]:
            case_id, arm, run = row["case_id"], row["arm"], Path(row["run_dir"])
            manifest, config = check_run(run, case_id)
            session = load(ROOT / "sessions" / f"{case_id}_{arm}.json")
            assert session["status"] == "completed" and session["run_dir"] == str(run), run
            assert not Path(session["socket"]).exists(), run
            tool_names = {item["function"]["name"] for item in session["tools"]}
            assert ("probe_context" in tool_names) == bool(
                protocol["base_config"]["editor"].get("context_probes", False)
            ), run
            assert row["tool_calls"] <= protocol["budgets"]["tools"], run
            assert row["forward_passes"] <= protocol["budgets"]["forwards"], run
            artifacts = load(run / "attributions.json")
            assert len(artifacts) == 1 and artifacts[0]["case_id"] == case_id, run
            artifact = artifacts[0]
            if arm == "none":
                assert config["attribution"]["mode"] == "skip", run
                assert artifact["status"] == "skipped" and artifact["graph_file"] is None, run
                assert not (run / "attribution_files").exists(), run
            else:
                assert config["attribution"]["mode"] == "artifacts", run
                assert artifact["status"] == "provided", run
                graph = Path(artifact["graph_file"])
                assert graph.resolve().is_relative_to((run / "attribution_files").resolve()), run
                check_hash(graph, artifact["graph_sha256"])
                directory = Path(config["attribution"]["artifact_dir"])
                index = load(directory / "index.json")[case_id]
                assert index["case_fingerprint"] == reference[case_id]["case_fingerprint"], run
                assert index["raw_response"] == reference[case_id]["generation"]["raw_response"], (
                    run
                )
                check_hash(directory / index["graph"], artifact["graph_sha256"])
                payload = load(graph)
                if arm == "context_only":
                    if payload["schema"] == "debug-xai.context-only.v1":
                        assert set(payload) == {"schema", "scope", "objective", "raw_files"}, run
                    else:
                        assert payload["schema"] == "debug-xai.multi-context-only.v1", run
                        assert set(payload) == {"schema", "scope", "objectives", "raw_files"}, run
                        assert payload["objectives"] == protocol["diagnostic_objectives"], run
                        assert all(
                            set(item) == {"label", "objective"} for item in payload["objectives"]
                        ), run
                    assert payload["raw_files"] == {}, run
                if "artifact_sha256" in protocol:
                    check_hash(graph, protocol["artifact_sha256"][arm])
                for raw in payload.get("raw_files", {}).values():
                    assert Path(raw["path"]).resolve().is_relative_to(PROJECT), run
                    check_hash(raw["path"], raw["sha256"])
            checkpoint = run / "checkpoints/final"
            saved = load(checkpoint / "manifest.json")
            check_hash(checkpoint / "weights.safetensors", saved["weights_sha256"])
            assert saved["base_fingerprint"] == before["expected_base_fingerprint"], run
            tensors = load_file(checkpoint / "weights.safetensors", device="cpu")
            assert set(tensors) == set(saved["edited_weights"]) == set(row["final_edited_weights"])
            for name, tensor in tensors.items():
                assert name.startswith("model.layers."), (run, name)
                assert bool(tensor.isfinite().all()), (run, name)
                original = source.get_tensor(name).to(tensor.dtype)
                assert tensor_hash(original) == saved["original_hashes"][name], (run, name)
            final = record(run / "final.jsonl")
            assert final["score"]["strict_prompt"] == row["strict"], run
            review = row["quality_review"]
            if review and review.get("final_record_sha256"):
                check_hash(run / "final.jsonl", review["final_record_sha256"])
            summary, proof = load(run / "summary.json"), None
            if row["strict"]:
                assert summary["accepted"] and record(run / "candidate.jsonl") == final, run
                proof = load(run / "verification.json")
                assert proof["records_identical"], run
                fresh = Path(proof["fresh_process_run_dir"])
                assert fresh != run, run
                check_run(fresh, case_id)
                for filename in ("candidate.jsonl", "final.jsonl"):
                    assert record(fresh / filename) == final, (run, filename)
            else:
                assert not summary["accepted"] and not tensors, run
                assert final == reference[case_id], run
            cells.append(
                {
                    "case_id": case_id,
                    "arm": arm,
                    "run_dir": str(run),
                    "strict": row["strict"],
                    "not_quality_rejected": row["not_quality_rejected"],
                    "tool_calls": row["tool_calls"],
                    "forward_passes": row["forward_passes"],
                    "edited_weights": sorted(tensors),
                    "checkpoint_sha256": saved["weights_sha256"],
                    "final_response_sha256": file_hash(run / "final.jsonl"),
                    "manifest_sha256": file_hash(run / "manifest.json"),
                    "dataset_sha256": manifest["dataset_sha256"],
                    "verification": proof,
                }
            )
    projection_root = Path(__file__).resolve().parent / "projections"
    projection_directories = protocol.get(
        "projection_directories",
        [str(projection_root / case_id) for case_id in protocol["case_ids"]],
    )
    for directory_name in projection_directories:
        directory = Path(directory_name)
        extraction = load(directory / "manifest.json")
        assert extraction["status"] == "complete", directory
        assert extraction["module_count"] == 56, directory
        assert extraction["unpatched_forward_max_abs_error"] == 0.0, directory
        for filename, entry in extraction["files"].items():
            check_hash(directory / filename, entry["sha256"])
    report = {
        "status": "passed" if complete else "completed_subset_passed",
        "complete": complete,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_cells": expected_cells,
        "checked_cells": len(cells),
        "checked_files": len(checked),
        "base_unchanged": True,
        "source_weights_sha256": file_hash(source_weights),
        "protocol_sha256": file_hash(ROOT / "protocol.json"),
        "results_sha256": file_hash(ROOT / "results.json"),
        "quality_reviews_sha256": file_hash(ROOT / "quality_reviews.json"),
        "audit_script_sha256": file_hash(Path(__file__)),
        "counts": results["counts"],
        "fresh_process_proofs": sum(cell["verification"] is not None for cell in cells),
        "cells": cells,
    }
    write_json(ROOT / ("final_audit.json" if complete else "partial_audit.json"), report)
    return {key: value for key, value in report.items() if key != "cells"}


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "collect", "verify", "audit"])
    parser.add_argument("--case-id")
    parser.add_argument("--arm")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.root is not None:
        if args.command == "prepare":
            parser.error("Use a study-specific setup script for a new root")
        candidate = args.root.resolve()
        if not candidate.is_relative_to(Path(__file__).resolve().parent):
            parser.error("Study root must remain inside this experiment")
        ROOT = candidate
    if args.command == "prepare":
        prepare()
    elif args.command == "collect":
        print(json.dumps(collect()["counts"], indent=2))
    elif args.command == "audit":
        print(json.dumps(audit(args.allow_incomplete), indent=2))
    else:
        if not args.case_id or not args.arm:
            parser.error("verify needs --case-id and --arm")
        print(json.dumps(verify(args.case_id, args.arm), indent=2))


if __name__ == "__main__":
    main()
