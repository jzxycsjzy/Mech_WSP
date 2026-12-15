import json
import re
from pathlib import Path
from uuid import uuid4

import torch
from autosaddler.v2.core.domain import (
    ArtifactRef,
    Candidate,
    canonical_json,
    sha256_digest,
    to_json_value,
)
from autosaddler.v2.harness.component_map import ComponentMapHarnessSpace
from autosaddler.v2.storage.local import LocalRunStore
from safetensors.torch import load_file, save_file

from ..io import append_jsonl, file_hash
from ..weights import WeightStore
from .settings import json_text, write_json4

BASE_KEY = "__base_fingerprint__"


class EvolutionWeightStore(WeightStore):
    def checkpoint(self, checkpoint_id):
        destination = self._checkpoint_path(checkpoint_id)
        if destination.exists():
            raise FileExistsError(destination)
        temporary_id = "pending-" + uuid4().hex
        temporary = self._checkpoint_path(temporary_id)
        try:
            result = super().checkpoint(temporary_id)
            manifest = temporary / "manifest.json"
            write_json4(manifest, json.loads(manifest.read_text()))
            temporary.rename(destination)
            return {**result, "checkpoint_id": checkpoint_id, "path": str(destination)}
        finally:
            if temporary.exists():
                for item in temporary.iterdir():
                    item.unlink()
                temporary.rmdir()


class ReadableRunStore(LocalRunStore):
    def initialize(self, *, resolved_config, resolved_entities):
        super().initialize(
            resolved_config=resolved_config,
            resolved_entities={
                key: value if isinstance(value, str) else json_text(to_json_value(value))
                for key, value in resolved_entities.items()
            },
        )

    def write_json(self, relative_path, value, *, kind):
        return self.write_text(relative_path, json_text(to_json_value(value)), kind=kind)

    def refresh_projections(self):
        super().refresh_projections()
        for name in (
            "snapshot.json",
            "evolution_dag.json",
            "manifest.json",
            "metrics-summary.json",
            "strategy/lessons.json",
        ):
            path = self.run_dir / name
            if path.exists():
                write_json4(path, json.loads(path.read_text()))


class WeightSpace(ComponentMapHarnessSpace):
    """Whole-tensor EvoDAG components backed by immutable, deduplicated safetensors."""

    def __init__(self, weights, backend, run_dir):
        self.weights = weights
        self.backend = backend
        self.run_dir = Path(run_dir)
        self.blob_root = self.run_dir / "tensor_blobs"
        self.blob_root.mkdir(parents=True, exist_ok=True)
        baseline = {name: "base" for name in weights.parameters}
        baseline[BASE_KEY] = weights.base_fingerprint
        super().__init__(
            baseline=baseline,
            store_root=self.run_dir / "candidates",
            validator=self._validate_tensors,
        )

    def components(self, candidate_id):
        return self._load(candidate_id)

    def seed(self):
        candidate = getattr(self, "_initial_candidate", None)
        if candidate is not None:
            return self.adopt_initial_candidate(candidate)
        return super().seed()

    def adopt_initial_candidate(self, candidate):
        """Select verified imported state without redefining base tensors or checking out.

        The original component baseline continues to define resets and capture().
        Replay, rather than this seed selection, chooses the incumbent to restore.
        """
        previous = getattr(self, "_initial_candidate", None)
        if previous is not None and candidate != previous:
            raise ValueError("An adopted initial candidate cannot be replaced")
        if candidate.space != "weight-tensors/v1":
            raise ValueError("Imported candidate must use the weight tensor space")
        components = self.components(candidate.candidate_id)
        directory = self.store_root / candidate.candidate_id[7:]
        path = directory / "candidate.json"
        expected_uri = f"candidates/{candidate.candidate_id[7:]}/candidate.json"
        if (candidate.artifact.uri != expected_uri
                or candidate.artifact.kind != "weight-component-map"
                or candidate.artifact.sha256 != f"sha256:{file_hash(path)}"
                or candidate.artifact.bytes != path.stat().st_size):
            raise ValueError("Imported candidate artifact identity differs")
        lineage = {"parent_ids": list(candidate.parent_ids), "change": to_json_value(candidate.change)}
        if json.loads((directory / "lineage.json").read_text()) != lineage:
            raise ValueError("Imported candidate lineage differs")
        if components.get(BASE_KEY) != self._baseline.get(BASE_KEY):
            raise ValueError("Imported candidate changes original base identity")
        self._initial_candidate = candidate
        return candidate

    def _blob(self, digest):
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError("Invalid tensor blob identity")
        path = self.blob_root / f"{digest[7:]}.safetensors"
        if file_hash(path) != digest[7:]:
            raise ValueError("Tensor blob checksum mismatch")
        values = load_file(path)
        if set(values) != {"value"}:
            raise ValueError("Tensor blob must contain exactly one tensor")
        return values["value"]

    def _validate_tensors(self, components):
        if components.get(BASE_KEY) != self.weights.base_fingerprint:
            raise ValueError("The original base model identity is immutable")
        for name, digest in components.items():
            if name == BASE_KEY or digest == "base":
                continue
            self.weights._check_layer_policy(name)
            tensor = self._blob(digest)
            architecture = self.weights.architecture[name]
            if list(tensor.shape) != architecture["shape"]:
                raise ValueError(f"Tensor shape mismatch: {name}")
            if str(tensor.dtype) != architecture["dtype"] or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid tensor dtype or values: {name}")
            self.weights._check_edit_policy(name, tensor)

    def _publish(self, components, *, parent_ids, change):
        self._validate(components)
        candidate_id = sha256_digest(canonical_json(components))
        if candidate_id in parent_ids:
            raise ValueError("An EvoDAG candidate cannot be its own parent")
        directory = self.store_root / candidate_id[7:]
        path = directory / "candidate.json"
        lineage = {"parent_ids": list(parent_ids), "change": to_json_value(change)}
        if path.exists():
            if json.loads(path.read_text()) != dict(components):
                raise ValueError("Candidate content checksum mismatch")
            if json.loads((directory / "lineage.json").read_text()) != lineage:
                raise ValueError("Candidate already exists with another lineage; select it instead")
        else:
            staging = self.store_root / f".pending-{uuid4().hex}"
            staging.mkdir(parents=True)
            try:
                write_json4(staging / "candidate.json", dict(components))
                write_json4(staging / "lineage.json", lineage)
                for item in staging.iterdir():
                    item.chmod(0o444)
                staging.rename(directory)
            finally:
                if staging.exists():
                    for item in staging.iterdir():
                        item.unlink()
                    staging.rmdir()
        return Candidate(
            candidate_id=candidate_id,
            parent_ids=parent_ids,
            space="weight-tensors/v1",
            artifact=ArtifactRef(
                uri=f"candidates/{candidate_id[7:]}/candidate.json",
                kind="weight-component-map",
                sha256=f"sha256:{file_hash(path)}",
                bytes=path.stat().st_size,
            ),
            change=change,
        )

    def begin_mutation(self, parent, context):
        session = super().begin_mutation(parent, context)
        write_json4(session.workspace / "candidate.json", self.components(parent.candidate_id))
        return session

    def apply_updates(self, session, updates):
        if BASE_KEY in updates:
            raise ValueError("Base identity is not an editable component")
        for name in updates:
            self.weights._check_layer_policy(name)
        super().apply_updates(session, updates)
        path = session.workspace / "candidate_updates.json"
        write_json4(path, json.loads(path.read_text()))

    @torch.no_grad()
    def checkout(self, candidate_id):
        components = self.components(candidate_id)
        # Revalidate at the direct-copy boundary, even for a preloaded component map.
        self._validate(components)
        tensors = {
            name: self._blob(value)
            for name, value in components.items()
            if name != BASE_KEY and value != "base"
        }
        self.weights.reset()
        for name, tensor in tensors.items():
            if name not in self.weights.originals:
                self.weights.originals[name] = self.weights.parameters[name].detach().cpu().clone()
            self.weights.parameters[name].copy_(tensor)
        self.weights.revision += 1
        self.backend.reload_weights(self.weights.revision)
        append_jsonl(
            self.weights.root / "edits.jsonl",
            {
                "operation": "evolution_checkout",
                "candidate_id": candidate_id,
                "revision": self.weights.revision,
            },
        )

    def absorb_session_originals(self, session_weights):
        # Session originals refer to its parent; untouched tensors still equal the global base.
        for name in session_weights.originals:
            self.weights._check_layer_policy(name)
        for name, tensor in session_weights.originals.items():
            if name not in self.weights.originals:
                self.weights.originals[name] = tensor.clone()

    def capture(self):
        components = dict(self._baseline)
        for name in self.weights.changed_names():
            self.weights._check_layer_policy(name)
        for name in self.weights.changed_names():
            temporary = self.blob_root / f"{uuid4().hex}.tmp"
            save_file(
                {"value": self.weights.parameters[name].detach().cpu().contiguous()}, temporary
            )
            digest = file_hash(temporary)
            destination = self.blob_root / f"{digest}.safetensors"
            if destination.exists():
                if file_hash(destination) != digest:
                    raise ValueError("Existing tensor blob is corrupt")
                temporary.unlink()
            else:
                temporary.replace(destination)
                destination.chmod(0o444)
            components[name] = f"sha256:{digest}"
        self._validate(components)
        return components

    def validate_selection(self, output, allowed):
        parents = output["parent_ids"]
        if not parents or len(set(parents)) != len(parents) or not set(parents) <= set(allowed):
            raise ValueError("Evolution must select unique accepted parents")
        values = {parent: self.components(parent) for parent in parents}
        combined = dict(values[parents[0]])
        used = set()
        for name, parent in output["component_sources"].items():
            if name == BASE_KEY or name not in combined or parent not in values:
                raise ValueError("Invalid component source")
            if parent == parents[0]:
                raise ValueError("Omit components inherited from the first parent")
            combined[name] = values[parent][name]
            used.add(parent)
        if used != set(parents[1:]):
            raise ValueError("Every additional parent must supply a component")
        self._validate(combined)
        if used:
            candidate_id = sha256_digest(canonical_json(combined))
            if (self.store_root / candidate_id[7:]).exists():
                raise ValueError("Composition reproduces an existing candidate; select it instead")

    def export_selected(self, candidate_id):
        self.checkout(candidate_id)
        checkpoint_id = "selected-" + candidate_id[7:23]
        path = self.weights.root / "checkpoints" / checkpoint_id
        if path.exists():
            self.weights.load_checkpoint(path)
            if self.capture() != self.components(candidate_id):
                raise ValueError("Previously exported selected checkpoint differs")
        else:
            self.weights.checkpoint(checkpoint_id)
        write_json4(path / "manifest.json", json.loads((path / "manifest.json").read_text()))
        result = {
            "candidate_id": candidate_id,
            "checkpoint": str(path.resolve()),
            "base_model": self.weights.identity,
            "base_fingerprint": self.weights.base_fingerprint,
            "edited_weights": self.weights.changed_names(),
            "full_model": False,
        }
        write_json4(self.run_dir / "selected_checkpoint.json", result)
        return result
