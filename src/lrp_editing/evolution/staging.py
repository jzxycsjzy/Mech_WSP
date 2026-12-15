import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from autosaddler.v2.core.run_state import RunState

from ..io import file_hash
from .settings import json_text, write_json4
from .space import ReadableRunStore

CONTROL_SOURCES = {
    "cli.py",
    "evolution/settings.py",
    "evolution/runner.py",
    "evolution/comparison.py",
    "evolution/staging.py",
}


def implementation_sources():
    root = Path(__file__).resolve().parents[1]
    return {
        str(path): file_hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in (".py", ".txt")
    }


def validate_run_store(store):
    try:
        store.validate_integrity()
        return
    except ValueError as error:
        if str(error) != "Event log checksum mismatch":
            raise
    manifest = json.loads((store.run_dir / "manifest.json").read_text())
    events = store.events()
    previous = manifest["event_log"]
    lines = store.events_path.read_bytes().splitlines(keepends=True)
    count = previous["last_sequence"]
    prefix = b"".join(lines[:count])
    if len(events) <= count or "sha256:" + hashlib.sha256(prefix).hexdigest() != previous["sha256"]:
        raise ValueError("Cannot rebuild projections: previous event prefix changed")
    write_json4(
        store.run_dir / "amendments/projection_recovery.json",
        {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "reason": "Durable events were appended before disposable projections were refreshed",
            "previous_event_count": count,
            "recovered_event_count": len(events),
            "previous_event_prefix_sha256": previous["sha256"],
            "resolved_entities_verified": True,
            "events_modified": False,
        },
    )
    store.refresh_projections()
    store.validate_integrity()


def extend_run(settings, manifest, run_dir):
    """Explicit, journaled budget amendment; caller must hold the run lock."""
    run_dir = Path(run_dir)
    store = ReadableRunStore(run_dir=run_dir, run_id=run_dir.name)
    old = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    new = settings.resolved()
    pending = [
        path
        for path in (run_dir / "amendments").glob(f"epochs_*_to_{settings.epochs}/plan.json")
        if not (path.parent / "completed.json").exists()
    ]
    if len(pending) > 1:
        raise ValueError("Multiple pending epoch amendments require investigation")
    if pending:
        pending_plan = json.loads(pending[0].read_text())
        old = yaml.safe_load(pending_plan["before"]["resolved_config.yaml"])
    elif old == new:
        validate_run_store(store)
        if json.loads((run_dir / "resolved/implementation.json").read_text()) != (
            implementation_sources()
        ):
            raise ValueError("Implementation changed after extension")
        if json.loads((run_dir / "resolved/splits.json").read_text()) != manifest:
            raise ValueError("Manifest changed after extension")
        return {"status": "already_extended", "epochs": settings.epochs}
    permitted = {"epochs", "manifest_path", "milestone_epochs"}
    if {k: v for k, v in old.items() if k not in permitted} != {
        k: v for k, v in new.items() if k not in permitted
    }:
        raise ValueError("Only epochs, milestones and manifest_path may change when extending")
    if new["epochs"] <= old["epochs"]:
        raise ValueError("An extension must increase the epoch budget")
    audit = run_dir / "amendments" / f"epochs_{old['epochs']}_to_{new['epochs']}"
    plan_path = audit / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if yaml.safe_load(plan["after"]["resolved_config.yaml"]) != new:
            raise ValueError("Pending extension belongs to different settings")
        if json.loads(plan["after"]["resolved/implementation.json"]) != implementation_sources():
            raise ValueError("Implementation changed during pending extension")
        if json.loads(plan["after"]["resolved/splits.json"]) != manifest:
            raise ValueError("Manifest changed during pending extension")
    else:
        validate_run_store(store)
        events = store.events()
        if any(
            event.event_type
            in {
                "BestCandidateSelected",
                "OptimizationCompleted",
                "TestEvaluationStarted",
                "TestEvaluationCompleted",
                "RunCompleted",
            }
            for event in events
        ):
            raise ValueError("Extend before final selection or any test evaluation")
        started = {
            event.payload["iteration"] for event in events if event.event_type == "IterationStarted"
        }
        completed = {
            event.payload["iteration"]
            for event in events
            if event.event_type == "IterationCompleted"
        }
        if started != completed:
            raise ValueError("Extension requires a completed iteration boundary")
        previous_manifest = json.loads((run_dir / "resolved/splits.json").read_text())
        excluded = {"settings", "iterations"}
        if {k: v for k, v in previous_manifest.items() if k not in excluded} != {
            k: v for k, v in manifest.items() if k not in excluded
        }:
            raise ValueError("Extension cannot change data, source assets or numerical runtime")
        previous_sources = json.loads((run_dir / "resolved/implementation.json").read_text())
        current_sources = implementation_sources()
        root = Path(__file__).resolve().parents[1]
        changed = {}
        for name in sorted(previous_sources.keys() | current_sources.keys()):
            before, after = previous_sources.get(name), current_sources.get(name)
            if before == after:
                continue
            relative = Path(name).relative_to(root)
            if relative.as_posix() not in CONTROL_SOURCES or after is None:
                raise ValueError(f"Extension cannot upgrade editing implementation: {relative}")
            if before is not None:
                archived = audit / "original_sources" / relative
                if not archived.is_file() or file_hash(archived) != before:
                    raise ValueError(f"Archive the original implementation first: {relative}")
            changed[name] = {"before": before, "after": after}
        replacements = {
            "resolved_config.yaml": yaml.safe_dump(new, sort_keys=True),
            "resolved/splits.json": json_text(manifest),
            "resolved/implementation.json": json_text(current_sources),
        }
        prefix = store.events_path.read_bytes()
        plan = {
            "schema": "lrp-epoch-extension/v1",
            "before": {name: (run_dir / name).read_text() for name in replacements},
            "after": replacements,
            "event_prefix_bytes": len(prefix),
            "event_prefix_sha256": hashlib.sha256(prefix).hexdigest(),
            "event_payload": {
                "previous_epochs": old["epochs"],
                "epochs": new["epochs"],
                "milestone_epochs": list(settings.milestone_epochs),
                "completed_iterations_preserved": len(completed),
                "implementation_changes": changed,
                "archive": str(audit.resolve()),
                "reason": "User-requested extension; editing and evaluation protocol unchanged",
            },
        }
        write_json4(plan_path, plan)
    prefix = store.events_path.read_bytes()[: plan["event_prefix_bytes"]]
    if hashlib.sha256(prefix).hexdigest() != plan["event_prefix_sha256"]:
        raise ValueError("Original event prefix changed during extension")
    for name, text in plan["after"].items():
        path = run_dir / name
        if path.read_text() not in (plan["before"][name], text):
            raise ValueError(f"Unexpected concurrent amendment: {name}")
    for name, text in plan["after"].items():
        path = run_dir / name
        temporary = path.with_name(path.name + ".extend.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    store.refresh_projections()
    store.append(
        "ExtensionStateChanged",
        f"{store.run_id}:extend:epochs:{settings.epochs}",
        {
            "namespace": "lrp_editing.epoch_budget",
            "schema_version": "lrp-epoch-extension/v1",
            **plan["event_payload"],
        },
    )
    store.validate_integrity()
    result = {
        "status": "extended",
        "epochs": settings.epochs,
        "iterations": settings.iterations,
        "archive": str(audit.resolve()),
        "event_prefix_preserved": True,
    }
    write_json4(audit / "completed.json", result)
    return result


def save_milestone(host, engine, event):
    completed = event.payload["iteration"] + 1
    per_epoch = host.settings.batches_per_epoch
    if completed % per_epoch or completed // per_epoch not in host.settings.milestone_epochs:
        return
    epoch = completed // per_epoch
    path = host.store.run_dir / "milestones" / f"epoch_{epoch}.json"
    if path.exists():
        value = json.loads(path.read_text())
        if value["event_sequence"] != event.sequence:
            raise ValueError("Milestone boundary changed")
    else:
        state = RunState.replay(host.store.events()[: event.sequence])
        ranked = []
        for candidate_id in state.accepted_candidate_ids:
            evaluations = [
                evaluation
                for evaluation in state.evaluations.values()
                if evaluation.candidate_id == candidate_id and evaluation.split == "development"
            ]
            if evaluations:
                ranked.append((state.candidates[candidate_id], evaluations[-1]))
        candidate, evaluation = engine.policies.ranking.select(ranked)
        host.space.checkout(candidate.candidate_id)
        checkpoint_id = f"epoch-{epoch}-{candidate.candidate_id[7:23]}"
        checkpoint_path = host.weights.root / "checkpoints" / checkpoint_id
        try:
            if checkpoint_path.exists():
                host.weights.load_checkpoint(checkpoint_path)
                if host.space.capture() != host.space.components(candidate.candidate_id):
                    raise ValueError("Milestone checkpoint differs from its selected candidate")
            else:
                host.weights.checkpoint(checkpoint_id)
            checkpoint = {
                "candidate_id": candidate.candidate_id,
                "checkpoint": str(checkpoint_path.resolve()),
                "base_fingerprint": host.weights.base_fingerprint,
                "full_model": False,
            }
        finally:
            host.space.checkout(host.seed_id)
        value = {
            "epochs": epoch,
            "completed_iterations": completed,
            "event_sequence": event.sequence,
            "selected_candidate_id": candidate.candidate_id,
            "development_score": evaluation.aggregate_score,
            "development_evaluation_id": evaluation.evaluation_id,
            "accepted_candidate_count": len(state.accepted_candidate_ids) - 1,
            "checkpoint": checkpoint,
            "test_used": False,
            "next_epoch_target": next(
                (mark for mark in host.settings.milestone_epochs if mark > epoch), None
            ),
        }
        write_json4(path, value)
    host.store.append(
        "ExtensionStateChanged",
        f"{host.store.run_id}:milestone:epoch:{epoch}",
        {"namespace": "lrp_editing.epoch_milestone", **value},
    )


def install_milestones(host, engine):
    if not host.settings.milestone_epochs:
        return
    for event in host.store.events_of_type("IterationCompleted"):
        save_milestone(host, engine, event)
    previous_hook = host.store.transition_hook

    def transition(event):
        if event.event_type == "IterationCompleted":
            if shutil.disk_usage(host.store.run_dir).free < 8 * 1024**3:
                raise RuntimeError(
                    "Less than 8 GiB free; stopped at a recoverable iteration boundary"
                )
            save_milestone(host, engine, event)
        if previous_hook is not None:
            previous_hook(event)

    host.store.transition_hook = transition
