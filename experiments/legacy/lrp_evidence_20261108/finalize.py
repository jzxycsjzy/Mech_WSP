"""Bind the completed studies into one final exploration audit."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from lrp_editing.io import file_hash

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text())


def check_hash(path, expected):
    assert file_hash(Path(path)) == expected, path


def check_candidate_review(row):
    log = Path(row["run_dir"]) / "agent.jsonl"
    check_hash(log, row["agent_jsonl_sha256"])
    responses = set()
    for line in log.read_text().splitlines():
        event = json.loads(line)
        if event.get("event") != "tool_result" or event.get("name") != "evaluate_cases":
            continue
        pending = [event.get("result")]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if "score" in value and value.get("case_id") == "1001":
                    if value["score"]["strict_prompt"]:
                        generation = value["generation"]
                        responses.add(generation.get("response", generation["raw_response"]))
                else:
                    pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
    assert len(responses) == row["distinct_strict_passing_responses"], log


def main():
    provenance_path = ROOT / "editor_runtime_provenance.json"
    provenance = load(provenance_path)
    trials = provenance["trials"]
    assert len(trials) == provenance["trial_count"] == 30
    assert len({row["agent_id"] for row in trials}) == 30
    for row in trials:
        uuid.UUID(row["agent_id"])
    declared = {(row["study"], row["case_id"], row["arm"]) for row in trials}
    observed, studies, bound_files = set(), {}, {}
    source_hashes = set()
    for study, directory in provenance["study_roots"].items():
        root = Path(directory)
        protocol = load(root / "protocol.json")
        audit = load(root / "final_audit.json")
        results = load(root / "results.json")
        assert audit["status"] == "passed" and audit["complete"], study
        expected = {(study, case, arm) for case in protocol["case_ids"] for arm in protocol["arms"]}
        assert audit["checked_cells"] == audit["expected_cells"] == len(expected)
        assert len(results["runs"]) == len(expected)
        for filename, key in (
            ("protocol.json", "protocol_sha256"),
            ("results.json", "results_sha256"),
            ("quality_reviews.json", "quality_reviews_sha256"),
        ):
            check_hash(root / filename, audit[key])
            bound_files[str(root / filename)] = audit[key]
        bound_files[str(root / "final_audit.json")] = file_hash(root / "final_audit.json")
        for row in results["runs"]:
            key = study, row["case_id"], row["arm"]
            assert key not in observed
            observed.add(key)
            session = load(root / "sessions" / f"{row['case_id']}_{row['arm']}.json")
            assert session["status"] == "completed" and not Path(session["socket"]).exists()
            assert session["run_dir"] == row["run_dir"]
            assert row["tool_calls"] <= 100 and row["forward_passes"] <= 10
            if row["strict"]:
                assert row["quality_review"] is not None and row["verified"], key
                check_hash(
                    Path(row["run_dir"]) / "final.jsonl",
                    row["quality_review"]["final_record_sha256"],
                )
        assert observed & expected == expected
        source_hashes.add(audit["source_weights_sha256"])
        studies[study] = {
            "root": str(root),
            "case_ids": protocol["case_ids"],
            "counts": results["counts"],
            "audited_cells": audit["checked_cells"],
            "fresh_process_proofs": audit["fresh_process_proofs"],
        }
    assert observed == declared
    replication_counts = {}
    for arm in ("context_only", "projection_packet"):
        replication_counts[arm] = {
            key: sum(
                studies[study]["counts"][arm][key] for study in ("replication-1", "replication-2")
            )
            for key in studies["replication-1"]["counts"][arm]
        }
    transfer_root = ROOT / "transfer_study"
    transfer = load(transfer_root / "final_audit.json")
    assert transfer["status"] == "passed" and len(transfer["cells"]) == 6
    cross_root = ROOT / "crosscase_study"
    cross = load(cross_root / "final_audit.json")
    assert cross["status"] == "passed" and len(cross["outcomes"]) == 14
    matched_root = ROOT / "matched_transfer_study"
    matched = load(matched_root / "final_audit.json")
    assert matched["status"] == "passed" and len(matched["outcomes"]) == 4
    for root, audit, script in (
        (transfer_root, transfer, "audit_transfer.py"),
        (cross_root, cross, "crosscase.py"),
        (matched_root, matched, "matched_transfer.py"),
    ):
        check_hash(ROOT / script, audit["audit_script_sha256"])
        for filename, key in (
            ("protocol.json", "protocol_sha256"),
            ("quality_reviews.json", "quality_reviews_sha256"),
        ):
            check_hash(root / filename, audit[key])
            bound_files[str(root / filename)] = audit[key]
        bound_files[str(root / "final_audit.json")] = file_hash(root / "final_audit.json")
    for row in transfer["cells"]:
        check_hash(
            Path(row["run_dir"]) / "candidate.jsonl", row["quality_review"]["candidate_sha256"]
        )
    for row in cross["outcomes"]:
        check_hash(Path(row["run_dir"]) / "final.jsonl", row["final_record_sha256"])
    for row in matched["outcomes"]:
        check_hash(
            Path(row["run_dir"]) / "candidate.jsonl", row["quality_review"]["candidate_sha256"]
        )
    cross_counts = {}
    for arm in ("multi_objective", "four_columns"):
        rows = [row for row in cross["outcomes"] if row["arm"] == arm]
        cross_counts[arm] = {
            "cases": len(rows),
            "comma_constraint_pass": sum(row["comma_constraint_pass"] for row in rows),
            "strict_prompt_pass": sum(row["strict_prompt"] for row in rows),
            "strict_not_quality_rejected": sum(
                row["strict_prompt"] and row["quality_review"]["decision"] != "rejected"
                for row in rows
            ),
            "regressed_instruction_checks": sum(
                len(row["regressed_instruction_indices"]) for row in rows
            ),
            "cases_with_instruction_regressions": [
                row["case_id"] for row in rows if row["regressed_instruction_indices"]
            ],
        }
    control_root = ROOT.parent / "mit_prompt_no_lrp_20261108"
    control = load(control_root / "final_audit.json")
    assert control["status"] == "passed" and control["no_lrp_arms"] == 21
    check_hash(control_root / "results.json", control["results_sha256"])
    source_hashes.add(control["source_weights_sha256"])
    assert source_hashes == {"f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}
    check_hash(control["source_weights_path"], control["source_weights_sha256"])
    candidate_reviews = load(ROOT / "replication_study/candidate_quality_review.json")["trials"]
    discovery_reviews = load(ROOT / "objective_study/candidate_quality_comparison.json")
    candidate_reviews.extend(
        discovery_reviews[arm] for arm in ("context_only", "projection_packet")
    )
    for row in candidate_reviews:
        check_candidate_review(row)
    parameter_path = ROOT / "parameter_statistics/summary.json"
    parameters = load(parameter_path)
    assert parameters["status"] == "passed"
    assert parameters["total_unique_scalar_parameters"] == 596049920
    assert parameters["source_weights_sha256"] == control["source_weights_sha256"]
    assert parameters["totals"]["current_astra_trials"] == 30
    assert parameters["totals"]["historical_trials"] == 21
    assert parameters["totals"]["fixed_recipes"] == 1
    parameter_trials = {
        (row["study"], row["case_id"], row["arm"])
        for row in parameters["trials"]
        if row["cohort"] == "current_30"
    }
    assert parameter_trials == declared
    check_hash(ROOT / "parameter_statistics.py", parameters["script_sha256"])
    bound_files[str(ROOT / "parameter_statistics.py")] = parameters["script_sha256"]
    for path, digest in parameters["input_file_hashes"].items():
        check_hash(path, digest)
    for filename, digest in parameters["csv_hashes"].items():
        path = ROOT / "parameter_statistics" / filename
        check_hash(path, digest)
        bound_files[str(path)] = digest
    for row in parameters["trials"]:
        check_hash(row["mask_file"], row["mask_sha256"])
        bound_files[row["mask_file"]] = row["mask_sha256"]
        for stage in ("ever", "final"):
            count = sum(item["changed_elements"] for item in row[f"{stage}_parameters"])
            assert count == row[f"{stage}_changed_elements"]
            assert row[f"{stage}_percent_of_model"] == (
                100 * count / parameters["total_unique_scalar_parameters"]
            )
    for path in (
        provenance_path,
        ROOT / "replication_study/editor_assignment.txt",
        ROOT / "replication_study/design.json",
        ROOT / "objective_study/1001_mechanism_verification.json",
        ROOT / "objective_study/candidate_quality_comparison.json",
        ROOT / "context_study/3272_mechanism_comparison.json",
        ROOT / "replication_study/candidate_quality_review.json",
        control_root / "final_audit.json",
        ROOT / "storage_latest.json",
        ROOT / "report.md",
        parameter_path,
        ROOT.parents[1] / "README.md",
        ROOT.parents[1] / "framework_implementation.md",
        ROOT.parents[1] / "docs/debug_xai_integration.md",
    ):
        bound_files[str(path)] = file_hash(path)
    result = {
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "deadline_utc": load(ROOT / "protocol.json")["deadline_utc"],
        "audit_script_sha256": file_hash(Path(__file__)),
        "matched_editor_trials": 30,
        "studies": studies,
        "replication_only_counts": replication_counts,
        "fixed_transfer_candidate_records": 6,
        "source_norm_matched_control_records": 4,
        "crosscase_candidate_records": 14,
        "crosscase_counts": cross_counts,
        "mit_no_lrp_counts": control["counts"],
        "parameter_statistics": {
            "path": str(parameter_path),
            "total_unique_scalar_parameters": parameters["total_unique_scalar_parameters"],
            "current_groups": {
                condition: {
                    "trials": parameters["groups"][f"current_30/{condition}"]["trials"],
                    **{
                        stage: {
                            key: parameters["groups"][f"current_30/{condition}"][stage][key]
                            for key in ("union_changed_elements", "union_percent_of_model")
                        }
                        for stage in ("ever", "final")
                    },
                }
                for condition in ("w_o_evidence", "w_evidence")
            },
        },
        "base_unchanged": True,
        "source_weights_sha256": control["source_weights_sha256"],
        "all_declared_editor_sessions_closed": True,
        "bound_file_hashes": bound_files,
        "interpretation": (
            "Retained strict and not-quality-rejected counts do not establish full task quality. "
            "Report adaptive discovery separately from the two new paired repetitions. "
            "Fixed transfer and seven-case evaluation are not new Astra editing trials or "
            "independent holdout benchmarks; never merge their counts into a21-case arm rate. "
            "Additional source-norm-matched controls are post-hoc fixed recipes, not Astra "
            "searches, and match neither parameter norms nor arbitrary target-context effects. "
            "Both discovery arms and all four repetitions generated substantive comma-free "
            "itinerary candidates. Subjective editor retention differs from this broad partial "
            "quality criterion and does not establish a unique LRP repair capability."
        ),
    }
    (ROOT / "exploration_final_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if not isinstance(value, dict)}))


if __name__ == "__main__":
    main()
