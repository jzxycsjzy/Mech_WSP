"""Recompute LRP at measured trial weights without publishing scratch EvoDAG candidates."""

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from ..io import file_hash
from .online import digest
from .settings import write_json4


class EditedAttribution:
    def __init__(self, online, weights, parent_id, attributions, credit_overhead=None,
                 measurement_namespace=None):
        self.online, self.weights, self.parent_id = online, weights, parent_id
        self.credit_overhead = credit_overhead
        self.anchors = {a.case_id: a for a in attributions}
        self.measured = {}
        self.measured_files = {}
        self.fresh = getattr(online, "config", {}).get("fresh_edited_objectives", False)
        if self.fresh and (not self.anchors or any(
            not (anchor.graph_file and anchor.graph_sha256)
            for anchor in self.anchors.values()
        )):
            raise ValueError("Every exposed case requires a current-parent graph before editing")
        self.measurement_scope = digest({
            case_id: {"graph_sha256": anchor.graph_sha256,
                      "measurement_id": (anchor.graph or {}).get("measurement_id")}
            for case_id, anchor in self.anchors.items()
        })
        self.measurement_namespace = (
            str(measurement_namespace) if measurement_namespace is not None
            else str(online.root) + ":" + self.measurement_scope
        )
        self.measurement_sequence = 0
        self._pending_measurement = None
        self._active_measurement = None

    def extend_anchors(self, attributions):
        """Add verified W0 objectives without rebasing the live repair session."""
        additions = {}
        train = set(self.online.host.manifest["splits"]["train"])
        for anchor in attributions:
            if anchor.case_id not in train:
                raise ValueError("Only training cases may extend attribution anchors")
            previous = additions.get(anchor.case_id, self.anchors.get(anchor.case_id))
            if previous is not None:
                if previous != anchor:
                    raise ValueError("Existing parent attribution anchor cannot be replaced")
                continue
            if not (anchor.graph_file and anchor.graph_sha256):
                raise ValueError("A new case requires an actual parent attribution graph")
            path = Path(anchor.graph_file)
            if not path.is_file() or file_hash(path) != anchor.graph_sha256:
                raise ValueError("Parent attribution graph checksum mismatch")
            metadata = json.loads(path.read_text())["metadata"]
            if metadata["current_parent"]["candidate_id"] != self.parent_id:
                raise ValueError("Reference objective belongs to different parent weights")
            self.online.verify_graph(path.parent, self.parent_id)
            additions[anchor.case_id] = anchor
        if not additions:
            return
        self.anchors.update(additions)
        self.measurement_scope = digest({
            case_id: {"graph_sha256": anchor.graph_sha256,
                      "measurement_id": (anchor.graph or {}).get("measurement_id")}
            for case_id, anchor in self.anchors.items()
        })
        # A previous interrupted measurement did not include the new constraints.
        self._pending_measurement = self._active_measurement = None

    def ensure_transition(self, path, target_stage):
        """Lazy graph work receives the same editing-deadline credit as refresh."""
        started = time.monotonic() if self.credit_overhead is not None else None
        failed = True
        try:
            result = self.online.ensure_transition(path, target_stage)
            failed = False
            return result
        finally:
            if self.credit_overhead is not None:
                seconds = time.monotonic() - started
                self.credit_overhead(seconds)
                self.online.event("lazy_attribution_overhead", revision=self.weights.revision,
                                  seconds=seconds, failed=failed, target_stage=target_stage)

    def require_measured(self, components):
        identity = "sha256:" + digest(components)
        if identity != self.parent_id and self.measured.get(identity, set()) != set(self.anchors):
            raise ValueError(
                "Final weights require a successful edited attribution evaluation for every case"
            )
        if self.fresh and identity != self.parent_id:
            files = self.measured_files.get(identity, {})
            if set(files) != set(self.anchors):
                raise ValueError("Final weights require both fresh and matched graph artifacts")
            for pair in files.values():
                for path, checksum in pair:
                    if not path.is_file() or file_hash(path) != checksum:
                        raise ValueError("Final attribution graph artifact checksum mismatch")
                    self.online.verify_graph(path.parent, identity)

    def refresh(self, rows):
        started = time.monotonic() if self.credit_overhead is not None else None
        failed = True
        try:
            result = self._refresh(rows)
            failed = False
            return result
        finally:
            self._active_measurement = None
            if self.credit_overhead is not None:
                seconds = time.monotonic() - started
                self.credit_overhead(seconds)
                self.online.event(
                    "attribution_overhead", revision=self.weights.revision,
                    seconds=seconds, failed=failed,
                )

    def _refresh(self, rows):
        host = self.online.host
        if any(
            row["case_id"] not in self.anchors
            or row["case_id"] not in host.manifest["splits"]["train"]
            for row in rows
        ):
            raise ValueError("Only exposed training cases may enter edited attribution")
        host.space.absorb_session_originals(self.weights)
        components = host.space.capture()
        identity = "sha256:" + digest(components)
        manifest = self.online.root / "trial_weights" / identity[7:] / "candidate.json"
        if identity != self.parent_id:
            if manifest.exists():
                if json.loads(manifest.read_text()) != components:
                    raise ValueError("Scratch weight manifest checksum mismatch")
            else:
                write_json4(manifest, components)
        if self.fresh:
            evidence = digest({"candidate_id": identity, "rows": rows})
            # A failed refresh can resume its exact measurement. Once it succeeds,
            # the next evaluate_cases call must freshly attribute even identical output.
            if (self._pending_measurement is None
                    or self._pending_measurement["evidence"] != evidence):
                self.measurement_sequence += 1
                self._pending_measurement = {
                    "evidence": evidence,
                    "identity": digest({
                        "namespace": self.measurement_namespace,
                        "sequence": self.measurement_sequence,
                        "parent_measurement": self.measurement_scope,
                        "evidence": evidence,
                    }),
                }
            self._active_measurement = self._pending_measurement["identity"]
        summaries, files, verified_pairs = {}, {}, {}
        for row in rows:
            case_id = row["case_id"]
            if row["case_fingerprint"] != host.dataset.select([case_id])[0].fingerprint:
                raise ValueError("Edited attribution case fingerprint mismatch")
            anchor = self.anchors[case_id]
            if self.fresh:
                # Attribute the actual newly generated answer, and separately retain
                # the matched parent objective for an honest before/after comparison.
                if identity == self.parent_id:
                    source = Path(anchor.graph_file)
                    if file_hash(source) != anchor.graph_sha256:
                        raise ValueError("Parent attribution graph checksum mismatch")
                    self.online.verify_graph(source.parent, self.parent_id)
                    matched = anchor
                else:
                    matched = self._matched(identity, manifest, anchor)
                scoped_row = {
                    **row,
                    "attribution_measurement_id": digest({
                        "session_parent": self.parent_id,
                        "session_measurement": self.measurement_scope,
                        "refresh_measurement": self._active_measurement,
                        "candidate_id": identity,
                        "case_id": case_id,
                        "evidence": row,
                    }),
                }
                artifact = self.online.analyze(
                    identity, scoped_row,
                    weight_manifest=manifest if identity != self.parent_id else None,
                )
                for required in (matched, artifact):
                    if (not required.graph_file or not required.graph_sha256
                            or file_hash(Path(required.graph_file)) != required.graph_sha256):
                        raise ValueError("Fresh and matched current-weight graphs are both required")
                mode = "fresh_current_output_and_matched_parent_objective"
                verified_pairs[case_id] = tuple(
                    (Path(item.graph_file), item.graph_sha256) for item in (matched, artifact)
                )
            elif identity == self.parent_id:
                mode, artifact = "unchanged_parent", anchor
            elif anchor.graph_file:
                mode = "matched_parent_objective"
                artifact = self._matched(identity, manifest, anchor)
            elif not row["score"]["strict_prompt"]:
                mode = "new_failure_on_edited_output"
                artifact = self.online.analyze(identity, row, weight_manifest=manifest)
            else:
                mode, artifact = "no_error_before_or_after", anchor
            summaries[case_id] = {
                "mode": mode,
                "candidate_id": identity,
                "graph_sha256": artifact.graph_sha256,
            }
            if artifact.graph_file:
                files[case_id] = (Path(artifact.graph_file), artifact.graph_sha256)
            if mode == "matched_parent_objective":
                summaries[case_id].update(artifact.graph)
            elif self.fresh:
                matched_info = {
                    **(matched.graph or {}),
                    "candidate_id": identity,
                    "graph_file": matched.graph_file,
                    "graph_sha256": matched.graph_sha256,
                }
                summaries[case_id]["matched_parent_objective"] = matched_info
                summaries[case_id]["current_output_objective"] = artifact.graph
                # Preserve the old comparison fields for consumers and make clear
                # that those scores describe the matched parent decision.
                summaries[case_id].update({
                    key: matched_info[key]
                    for key in ("parent_score", "edited_score", "target_id", "contrast_id")
                    if key in matched_info
                })
        self.online.event(
            "trial_attribution_verified", revision=self.weights.revision, cases=summaries
        )
        self.measured.setdefault(identity, set()).update(summaries)
        if self.fresh:
            self.measured_files.setdefault(identity, {}).update(verified_pairs)
            self._pending_measurement = None
        return summaries, files

    def _matched(self, identity, manifest, anchor):
        source = Path(anchor.graph_file)
        if file_hash(source) != anchor.graph_sha256:
            raise ValueError("Parent attribution checksum mismatch")
        meta = json.loads(source.read_text())["metadata"]
        if self.fresh:
            self.online.verify_graph(source.parent, self.parent_id)
        if meta["current_parent"]["candidate_id"] != self.parent_id:
            raise ValueError("Reference objective belongs to different parent weights")
        target = meta["target"]["id"]
        contrast = meta["contrast"]["id"] if meta["contrast"] else None
        ids = meta["exact_input_ids"]
        online = self.online
        model = online.host.backend.model
        with torch.inference_mode():
            logits = (
                model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                .logits[0, -1]
                .float()
            )
            score = float(logits[target] - (logits[contrast] if contrast is not None else 0))
        key_parts = [
                identity,
                anchor.case_id,
                anchor.graph_sha256,
                online.implementation,
                online.config,
                file_hash(Path(__file__)),
            ]
        if self.fresh:
            if self._active_measurement is None:
                raise ValueError("Fresh matched attribution requires an active measurement")
            key_parts.append({"measurement_id": self._active_measurement})
        key = digest(key_parts)
        directory = online.root / "matched_trials" / key
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "completed.json"
        if receipt.exists():
            data = json.loads(receipt.read_text())
            graph_dir = directory / data["graph_directory"]
            if graph_dir.resolve().parent != directory.resolve() or data["cache_key"] != key:
                raise ValueError("Invalid matched attribution receipt")
            graph = online.verify_graph(graph_dir, identity)
            if file_hash(graph_dir / "attribution_graph.json") != data["sha256"]:
                raise ValueError("Matched attribution graph checksum mismatch")
        else:
            request = {
                "model": online.host.config.model.name_or_path,
                "prompt": meta["prompt"],
                "error_prefix": meta["error_prefix"],
                "exact_input_ids": ids,
                "target_token": meta["target"]["text"],
                "target_token_id": target,
                "contrast_token_id": contrast,
                "parent_manifest": str(manifest),
                "blob_root": str(online.host.space.blob_root),
                "candidate_id": identity,
                "device": online.config["device"],
                "dtype": online.host.config.model.dtype,
                "granularity": "block",
                "chunk_size": online.config["chunk_size"],
                "threads": online.host.settings.threads,
                "max_tokens": online.config["max_tokens"],
                "graph_format": "dense_npz",
            }
            graph_dir, graph = online.run_graph(directory, request, score)
        after = graph["metadata"]
        if (
            after["exact_input_ids"] != ids
            or after["target"] != meta["target"]
            or after["contrast"] != meta["contrast"]
            or not math.isclose(after["score"], score, rel_tol=0.0001, abs_tol=0.001)
        ):
            raise ValueError("Edited-weight graph does not match the live objective")
        path = graph_dir / "attribution_graph.json"
        checksum = file_hash(path)
        if not receipt.exists():
            write_json4(
                receipt,
                {
                    "cache_key": key,
                    "graph_directory": graph_dir.name,
                    "sha256": checksum,
                    "parent_graph_sha256": anchor.graph_sha256,
                },
            )
        return replace(
            anchor,
            graph_file=str(path),
            graph_sha256=checksum,
            graph={
                "parent_score": meta["score"],
                "edited_score": after["score"],
                "target_id": target,
                "contrast_id": contrast,
                "transition_coverage": after.get("transition_coverage", {"mode": "full"}),
            },
        )
