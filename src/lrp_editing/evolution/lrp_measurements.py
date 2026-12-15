"""Parent attribution, or a verified all-passed skip, for every training batch."""

import hashlib
import json
from pathlib import Path


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measured_records(run_dir, candidate_id, rows):
    # This identifies a requested measurement; only a verified graph establishes completion.
    identity = hashlib.sha256(
        json.dumps(
            dict(
                run_dir=str(run_dir),
                candidate_id=candidate_id,
                case_ids=[row["case_id"] for row in rows],
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return [{**row, "attribution_measurement_id": identity} for row in rows]


def attribute_training_batch(host, candidate_id, observations, context):
    config = host.settings.online_attribution
    if (
        not config
        or not config.get("all_cases")
        or context.split != "train"
        or context.purpose != "train_before"
    ):
        return
    records = [host.read_artifact(row.output) for row in observations]
    if not records or any("generation" not in row for row in records):
        raise ValueError("Every training case needs real generation for fresh LRP")
    case_ids = [row["case_id"] for row in records]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate training case in LRP measurement")
    if any(not row.is_valid for row in observations):
        raise ValueError("Every training observation must be valid before attribution or skip")
    entries = []
    for row, observation in zip(records, observations, strict=True):
        passed = row.get("score", {}).get("strict_prompt")
        tokens = row["generation"].get("token_ids")
        if (
            type(passed) is not bool
            or observation.score != float(passed)
            or observation.candidate_id != candidate_id
            or observation.case_id != row["case_id"]
        ):
            raise ValueError("Training score or candidate identity differs from its observation")
        if not isinstance(tokens, (list, tuple)) or any(type(token) is not int for token in tokens):
            raise ValueError("Training generation requires exact token IDs")
        entries.append(
            dict(
                case_id=row["case_id"],
                strict_prompt=passed,
                generated_token_ids_sha256=hashlib.sha256(
                    json.dumps(list(tokens)).encode()
                ).hexdigest(),
            )
        )
    all_passed = all(row["strict_prompt"] for row in entries)
    shared = getattr(getattr(getattr(host, "config", None), "model", None), "shared_lrp", False)
    deferred = shared and not all_passed
    if not all_passed and not deferred:
        artifacts = host.attributions(candidate_id, records)
        if [artifact.case_id for artifact in artifacts] != case_ids:
            raise ValueError("LRP coverage does not match the whole training batch")
        for entry, artifact in zip(entries, artifacts, strict=True):
            if (
                artifact.status != "provided"
                or not artifact.graph_file
                or not artifact.graph_sha256
            ):
                raise ValueError(
                    "Every mixed-batch case requires fresh LRP, including passing cases"
                )
            if file_sha(artifact.graph_file) != artifact.graph_sha256:
                raise ValueError("Batch attribution graph checksum changed")
            entry.update(graph_file=artifact.graph_file, graph_sha256=artifact.graph_sha256)
    key = hashlib.sha256(context.operation_id.encode()).hexdigest()
    host.store.write_json(
        "lrp_measurements/" + key + ".json",
        dict(
            candidate_id=candidate_id,
            operation_id=context.operation_id,
            iteration=context.iteration,
            global_iteration=context.iteration + getattr(host.settings, "training_batch_offset", 0),
            status=("skipped_all_passed" if all_passed else
                    "deferred_to_editing_baseline" if deferred else "measured"),
            reason=("all training cases pass the official checker" if all_passed else
                    "Shared search requires an independent TF parent baseline" if deferred else "mixed batch"),
            cases=entries,
        ),
        kind="batch-lrp-decision",
    )


def record_editing_attribution(host, candidate_id, records, artifacts, *, iteration,
                               operation_id, official_rows, search_backend, baseline_ref):
    """Seal search graphs without relabeling the official vLLM baseline as TF."""
    case_ids = [row["case_id"] for row in official_rows]
    if ([row["case_id"] for row in records] != case_ids
            or [item.case_id for item in artifacts] != case_ids):
        raise ValueError("Search attribution must cover exactly the official training batch")

    def entries(rows):
        result = []
        for row in rows:
            tokens = row["generation"]["token_ids"]
            passed = row["score"]["strict_prompt"]
            if (type(passed) is not bool or not isinstance(tokens, (list, tuple))
                    or not tokens or any(type(token) is not int for token in tokens)):
                raise ValueError("Search attribution requires exact generation and official scores")
            result.append(dict(case_id=row["case_id"], strict_prompt=passed,
                               generated_token_ids_sha256=hashlib.sha256(
                                   json.dumps(list(tokens)).encode()).hexdigest()))
        return result

    measured = entries(records)
    for row, artifact in zip(measured, artifacts, strict=True):
        if (artifact.status != "provided" or not artifact.graph_file or not artifact.graph_sha256
                or file_sha(artifact.graph_file) != artifact.graph_sha256):
            raise ValueError("Every search case requires verified current-parent attribution")
        row.update(graph_file=artifact.graph_file, graph_sha256=artifact.graph_sha256)
    key = hashlib.sha256(operation_id.encode()).hexdigest()
    host.store.write_json("lrp_measurements/" + key + ".json", dict(
        candidate_id=candidate_id, operation_id=operation_id, iteration=iteration,
        global_iteration=iteration + getattr(host.settings, "training_batch_offset", 0),
        status="measured", reason="shared-model editing baseline", protocol="shared-tf-lrp/v1",
        search_backend=search_backend, search_baseline=baseline_ref,
        official_cases=entries(official_rows), cases=measured,
    ), kind="batch-lrp-decision")
