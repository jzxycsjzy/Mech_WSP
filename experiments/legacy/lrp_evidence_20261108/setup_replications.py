"""Freeze two additional paired repetitions of the two-objective experiment."""

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lrp_editing.config import load_config
from lrp_editing.io import file_hash, write_json

SOURCE = Path(__file__).resolve().parent
DISCOVERY = SOURCE / "objective_study"
ROOT = SOURCE / "replication_study"


def load(path):
    return json.loads(path.read_text())


def main():
    previous = load(DISCOVERY / "protocol.json")
    discovery_runs = {
        arm: load(DISCOVERY / "sessions" / f"1001_{arm}.json")["run_dir"]
        for arm in previous["arms"]
    }
    assert all(
        load(Path(run) / "manifest.json")["status"] == "completed"
        for run in discovery_runs.values()
    )
    ROOT.mkdir(exist_ok=False)
    roots = []
    for replicate in (1, 2):
        root = ROOT / f"replicate_{replicate}"
        for folder in ("configs", "sessions", "hostlogs"):
            (root / folder).mkdir(parents=True)
        shutil.copytree(DISCOVERY / "artifacts", root / "artifacts")
        shutil.copytree(
            DISCOVERY / "engine_snapshot",
            root / "engine_snapshot",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        for filename, digest in previous["engine_hashes"].items():
            assert file_hash(root / "engine_snapshot/lrp_editing" / filename) == digest
        for filename in ("system_prompt.txt", "editor_protocol.txt"):
            shutil.copyfile(DISCOVERY / filename, root / filename)
        for arm in previous["arms"]:
            config = copy.deepcopy(load(DISCOVERY / "configs" / f"1001_{arm}.json"))
            config["output_root"] = str(root / "arms" / arm / "1001")
            config["attribution"]["artifact_dir"] = str(root / "artifacts" / arm / "1001")
            path = root / "configs" / f"1001_{arm}.json"
            write_json(path, config)
            load_config(path)
            assert (
                file_hash(root / "artifacts" / arm / "1001/evidence_packet.json")
                == previous["artifact_sha256"][arm]
            )
        protocol = {
            **previous,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "engine_snapshot": str(root / "engine_snapshot"),
            "replicate_index": replicate,
            "comparison": (
                "One of two additional paired repetitions frozen together after discovery. "
                "Fresh base and independent editor in each arm. Exact same engine, prompt, "
                "transport, evidence bytes, quality criterion and100/10 budgets. No editor "
                "receives prior trial outcomes or successful recipes. Report replication-only "
                "outcomes separately from the adaptively selected discovery trial."
            ),
            "adaptation_basis": {
                "discovery_protocol": str(DISCOVERY / "protocol.json"),
                "discovery_protocol_sha256": file_hash(DISCOVERY / "protocol.json"),
                "discovery_runs": discovery_runs,
                "discovery_summary_sha256": {
                    arm: file_hash(Path(run) / "summary.json")
                    for arm, run in discovery_runs.items()
                },
                "planned_additional_pairs": 2,
                "selection_note": (
                    "The case/objectives were selected after one LRP retained pass with "
                    "quality limitations and a diagnostic-only failure; not a new held-out case."
                ),
            },
        }
        write_json(root / "quality_reviews.json", {})
        write_json(root / "protocol.json", protocol)
        roots.append(str(root))
    write_json(
        ROOT / "design.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "roots": roots,
            "additional_trials": 4,
            "protocol_hashes": {root: file_hash(Path(root) / "protocol.json") for root in roots},
            "setup_script_sha256": file_hash(Path(__file__)),
        },
    )
    print(json.dumps({"frozen": roots, "additional_trials": 4}))


if __name__ == "__main__":
    main()
