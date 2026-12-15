"""Freeze a contextual-tool comparison with a diagnostic-only ablation."""

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.evidence import build_packet
from lrp_editing.io import file_hash, write_json
from lrp_editing.prompts import system_prompt

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE / "context_study"
PROJECT = SOURCE.parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    if (ROOT / "protocol.json").exists():
        raise FileExistsError("Context study is already frozen")
    validation = load(SOURCE / "context_validation.json")
    assert validation["weights_unchanged"]
    assert validation["backend_sha256"] == file_hash(PROJECT / "src/lrp_editing/backends.py")
    first = load(SOURCE / "protocol.json")
    cases = ["3272", "1012", "1944", "1001"]
    arms = ["none", "context_only", "projection_packet"]
    base = copy.deepcopy(first["base_config"])
    base["editor"]["context_probes"] = True
    dataset = Dataset.load(base["data"]["path"])
    baseline = {
        row["case_id"]: row
        for row in map(
            json.loads,
            (Path(first["reference_baseline"]) / "baseline.jsonl").read_text().splitlines(),
        )
    }
    for folder in ("configs", "sessions", "hostlogs", "artifacts"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for case_id in cases:
        case = dataset.select([case_id])[0]
        source = (
            SOURCE / "full_graphs/1001"
            if case_id == "1001"
            else PROJECT / "runs/attribution21_20261107/attributions" / case_id
        )
        entry = load(source / "index.json")[case_id]
        graph = source / entry["graph"]
        assert entry["case_fingerprint"] == case.fingerprint
        assert entry["raw_response"] == baseline[case_id]["generation"]["raw_response"]
        assert file_hash(graph) == load(source / "manifest.json")["files"][graph.name]["sha256"]
        packet = build_packet(graph, SOURCE / "projections" / case_id)
        context = {
            "schema": "debug-xai.context-only.v1",
            "scope": "NO LRP: diagnostic coordinates and forward-logit objective only.",
            "objective": packet["objective"],
            "raw_files": {},
        }
        for arm in arms:
            config = copy.deepcopy(base)
            config["data"]["edit_case_ids"] = [case_id]
            config["output_root"] = str(ROOT / "arms" / arm / case_id)
            config["attribution"] = {"mode": "skip", "artifact_dir": None, "include_images": False}
            if arm != "none":
                directory = ROOT / "artifacts" / arm / case_id
                directory.mkdir(parents=True)
                artifact = directory / "evidence_packet.json"
                write_json(artifact, context if arm == "context_only" else packet)
                assert artifact.stat().st_size <= 100_000
                write_json(directory / "index.json", {case_id: {**entry, "graph": artifact.name}})
                config["attribution"].update(mode="artifacts", artifact_dir=str(directory))
            path = ROOT / "configs" / f"{case_id}_{arm}.json"
            write_json(path, config)
            load_config(path)
    snapshot = ROOT / "engine_snapshot/lrp_editing"
    snapshot.mkdir(parents=True)
    for path in (PROJECT / "src/lrp_editing").glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    shutil.copytree(PROJECT / "src/lrp_editing/templates", snapshot / "templates")
    config = load_config(ROOT / "configs/3272_none.json")
    (ROOT / "system_prompt.txt").write_text(system_prompt(config.editor), encoding="utf-8")
    transport = (SOURCE / "editor_protocol.txt").read_text()
    transport = transport.replace(
        "Do not delegate, access the internet or modify files.",
        "Do not delegate or access the internet. You may write numeric cache files ONLY "
        "inside your own session run_dir/editor_scratch directory, using data returned by "
        "your tools or authorized evidence. Create that directory if needed. No other file "
        "writes are allowed; never modify model/data/evaluator/evidence files. Use "
        "numpy.load(..., allow_pickle=False) for numerical caches.",
    )
    (ROOT / "editor_protocol.txt").write_text(transport, encoding="utf-8")
    write_json(ROOT / "quality_reviews.json", {})
    protocol = {
        **first,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_ids": cases,
        "arms": arms,
        "base_config": base,
        "engine_snapshot": str(snapshot.parent),
        "engine_hashes": {
            str(path.relative_to(snapshot)): file_hash(path)
            for path in sorted(snapshot.rglob("*"))
            if path.is_file()
        },
        "system_prompt_sha256": file_hash(ROOT / "system_prompt.txt"),
        "transport_sha256": file_hash(ROOT / "editor_protocol.txt"),
        "context_probe_validation": str(SOURCE / "context_validation.json"),
        "comparison": (
            "All arms have identical opt-in baseline-prefix probes, prefix-preserving "
            "activation keys, numeric-cache permission, MIT edit policy and 100/10 budget. "
            "none receives no diagnostic annotation; context_only receives the same "
            "prefix/target/contrast/logit score as projection_packet but no relevance. "
            "The projection_packet versus context_only comparison isolates added LRP "
            "information more closely than comparison with none. One independent editor "
            "per cell; exploratory results, not statistically established causal effects."
        ),
        "quality": (
            "Reject empty/echo-only/garbled/repetitive checker passes. Cases 3272 and 1012 "
            "must add actual names/email after the exact required request repetition; "
            "1944 must contain an actual resume; 1001 must contain a substantive Japan "
            "itinerary, not merely a generic poem. Report other limitations separately."
        ),
    }
    write_json(ROOT / "protocol.json", protocol)
    print(json.dumps({"root": str(ROOT), "cases": cases, "arms": arms}, indent=2))


if __name__ == "__main__":
    main()
