"""Freeze a two-objective case1001 comparison without changing contextual tools."""

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.evidence import build_packet
from lrp_editing.io import file_hash, write_json

SOURCE = Path(__file__).resolve().parent
CONTEXT = SOURCE / "context_study"
ROOT = SOURCE / "objective_study"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    if ROOT.exists():
        raise FileExistsError("Objective study output must be new")
    previous = load(CONTEXT / "protocol.json")
    base = copy.deepcopy(previous["base_config"])
    case = Dataset.load(base["data"]["path"]).select(["1001"])[0]
    definitions = [
        ("itinerary_start", "1001_itinerary_start"),
        ("first_comma", "1001"),
    ]
    packets, raw_files, projection_directories = [], {}, []
    entry = None
    for label, directory_name in definitions:
        directory = SOURCE / "full_graphs" / directory_name
        current = load(directory / "index.json")[case.case_id]
        assert current["case_fingerprint"] == case.fingerprint
        if entry is not None:
            assert current == entry
        entry = current
        graph = directory / current["graph"]
        manifest = load(directory / "manifest.json")
        assert manifest["status"] == "complete"
        assert file_hash(graph) == manifest["files"][graph.name]["sha256"]
        projection = SOURCE / "projections" / directory_name
        packet = build_packet(graph, projection)
        raw_files.update(
            {f"{label}/{name}": value for name, value in packet.pop("raw_files").items()}
        )
        packets.append({"label": label, **packet})
        projection_directories.append(str(projection))
    payloads = {
        "context_only": {
            "schema": "debug-xai.multi-context-only.v1",
            "scope": "NO LRP: two diagnostic hypotheses with forward-logit objectives only. "
            "Contrast texts are proposed probes, not known correct continuations.",
            "objectives": [
                {"label": packet["label"], "objective": packet["objective"]} for packet in packets
            ],
            "raw_files": {},
        },
        "projection_packet": {
            "schema": "debug-xai.multi-evidence-packet.v1",
            "scope": "Selected LRP views for two diagnostic hypotheses, not a complete graph. "
            "Contrast texts are proposed probes, not known correct continuations. "
            "All authorized raw files are listed in this top-level raw_files map.",
            "objectives": packets,
            "raw_files": raw_files,
        },
    }
    for folder in ("configs", "sessions", "hostlogs", "artifacts"):
        (ROOT / folder).mkdir(parents=True)
    for arm, payload in payloads.items():
        directory = ROOT / "artifacts" / arm / case.case_id
        directory.mkdir(parents=True)
        artifact = directory / "evidence_packet.json"
        write_json(artifact, payload)
        assert artifact.stat().st_size <= 100_000
        write_json(directory / "index.json", {case.case_id: {**entry, "graph": artifact.name}})
        config = copy.deepcopy(base)
        config["data"]["edit_case_ids"] = [case.case_id]
        config["output_root"] = str(ROOT / "arms" / arm / case.case_id)
        config["attribution"] = {
            "mode": "artifacts",
            "artifact_dir": str(directory),
            "include_images": False,
        }
        path = ROOT / "configs" / f"{case.case_id}_{arm}.json"
        write_json(path, config)
        load_config(path)
    snapshot = ROOT / "engine_snapshot"
    shutil.copytree(
        CONTEXT / "engine_snapshot",
        snapshot,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for filename, digest in previous["engine_hashes"].items():
        assert file_hash(snapshot / "lrp_editing" / filename) == digest
    for filename in ("system_prompt.txt", "editor_protocol.txt"):
        shutil.copyfile(CONTEXT / filename, ROOT / filename)
    write_json(ROOT / "quality_reviews.json", {})
    failed = CONTEXT / "arms/projection_packet/1001/20261108T210605Z-ca524616"
    protocol = {
        **previous,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_ids": [case.case_id],
        "arms": list(payloads),
        "engine_snapshot": str(snapshot),
        "projection_directories": projection_directories,
        "comparison": (
            "Adaptive follow-up after the single-comma LRP arm produced punctuation passes "
            "without an acceptable itinerary. Same frozen context engine, prompt, transport, "
            "quality criterion and100/10 budgets. Both arms receive identical In-versus-Day "
            "initial-position and comma-versus-newline diagnostics; only projection_packet "
            "adds LRP data. Fresh base and independent editor in each arm. Additional trials, "
            "not a replacement for the failed original arm or proof of a causal LRP benefit."
        ),
        "adaptation_basis": {
            "run_dir": str(failed),
            "agent_log_sha256": file_hash(failed / "agent.jsonl"),
        },
        "diagnostic_objectives": payloads["context_only"]["objectives"],
        "artifact_sha256": {
            arm: file_hash(ROOT / "artifacts" / arm / case.case_id / "evidence_packet.json")
            for arm in payloads
        },
    }
    write_json(ROOT / "protocol.json", protocol)
    print(json.dumps({"root": str(ROOT), "cases": [case.case_id], "arms": list(payloads)}))


if __name__ == "__main__":
    main()
