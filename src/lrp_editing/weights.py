import hashlib
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import WeightConfig
from .io import append_jsonl, file_hash, write_json


def tensor_hash(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    flat = tensor.detach().reshape(-1)
    for chunk in flat.split(1024 * 1024):
        digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class WeightStore:
    def __init__(self, model: torch.nn.Module, identity: str, root: Path, limits: WeightConfig):
        self.model = model
        self.identity = identity
        self.root = root
        self.limits = limits
        self.parameters = dict(model.named_parameters())
        by_id = {id(value): name for name, value in self.parameters.items()}
        self.aliases = {
            name: by_id[id(value)] for name, value in model.named_parameters(remove_duplicate=False)
        }
        protected = {
            "model.norm.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.norm.weight",
            "model.language_model.embed_tokens.weight",
        }
        self.protected_parameters = {
            target for alias, target in self.aliases.items() if alias in protected
        }
        self.originals: dict[str, torch.Tensor] = {}
        self.revision = 0
        self.root.mkdir(parents=True, exist_ok=True)
        self.architecture = {
            name: {"shape": list(p.shape), "dtype": str(p.dtype)}
            for name, p in self.parameters.items()
        }
        digest = hashlib.sha256()
        for name, parameter in self.parameters.items():
            digest.update(name.encode())
            digest.update(tensor_hash(parameter).encode())
        self.base_fingerprint = digest.hexdigest()

    def _name(self, name: str) -> str:
        if name not in self.aliases:
            raise ValueError(f"Unknown parameter: {name}")
        return self.aliases[name]

    def _tensor(self, name: str, original: bool = False) -> torch.Tensor:
        name = self._name(name)
        if original and name in self.originals:
            return self.originals[name]
        return self.parameters[name].detach()

    def _check_layer_policy(self, name: str) -> str:
        canonical = self._name(name)
        if self.limits.allowed_layers is not None:
            # A tied tensor is writable only when every alias belongs to an allowed block.
            for alias, target in self.aliases.items():
                if target != canonical:
                    continue
                layer = re.fullmatch(r"(?:model\.)?(?:language_model\.)?layers\.(\d+)\..+", alias)
                if layer is None or int(layer[1]) not in self.limits.allowed_layers:
                    raise ValueError(
                        f"allowed_layers={list(self.limits.allowed_layers)} forbids writing "
                        f"{name} (alias {alias})"
                    )
        return canonical

    def is_writable(self, name: str) -> bool:
        canonical = self._name(name)
        try:
            self._check_layer_policy(canonical)
        except ValueError:
            return False
        return self.parameters[canonical].is_floating_point() and not (
            self.limits.edit_policy == "mit_exp8" and canonical in self.protected_parameters
        )

    def write_policy(self) -> dict:
        return {
            "allowed_layers": (
                None if self.limits.allowed_layers is None else list(self.limits.allowed_layers)
            ),
            "edit_policy": self.limits.edit_policy,
            "read_scope": "full_model",
        }

    def list_weights(self, contains: str = "", offset: int = 0, limit: int = 50) -> dict:
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("offset must be nonnegative and limit must be 1..100")
        names = [name for name in self.parameters if contains in name]
        return {
            "total": len(names),
            "write_policy": self.write_policy(),
            "weights": [
                {"name": name, **self.architecture[name], "writable": self.is_writable(name)}
                for name in names[offset : offset + limit]
            ],
        }

    def inspect_weight(self, name: str) -> dict:
        canonical = self._name(name)
        tensor = self._tensor(name)
        flattened = tensor.reshape(-1)
        stride = max(1, math.ceil(flattened.numel() / 8192))
        sample = flattened[::stride].double()
        return {
            "name": canonical,
            **self.architecture[canonical],
            "aliases": [alias for alias, target in self.aliases.items() if target == canonical],
            "sample_elements": sample.numel(),
            "sample_mean": sample.mean().item(),
            "sample_std": sample.std(unbiased=False).item(),
            "sample_min": sample.min().item(),
            "sample_max": sample.max().item(),
            "edited": canonical in self.changed_names(),
            "writable": self.is_writable(canonical),
            "write_policy": self.write_policy(),
        }

    def _selection(self, tensor: torch.Tensor, selection: list[list[int]] | None, limit: int):
        if selection is None:
            slices = tuple(slice(0, n) for n in tensor.shape)
            size = tensor.numel()
        else:
            if len(selection) != tensor.ndim:
                raise ValueError("Supply one [start, stop] interval per tensor dimension")
            slices, size = [], 1
            for bounds, dimension in zip(selection, tensor.shape, strict=True):
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or any(type(i) is not int for i in bounds)
                    or not 0 <= bounds[0] < bounds[1] <= dimension
                ):
                    raise ValueError("Invalid slice bounds; use nonempty, nonnegative intervals")
                slices.append(slice(*bounds))
                size *= bounds[1] - bounds[0]
            slices = tuple(slices)
        if size > limit:
            raise ValueError(
                f"Selection has {size} elements; limit is {limit}. Use a smaller slice"
            )
        return slices

    def read_weight(
        self, name: str, selection: list[list[int]] | None = None, original: bool = False
    ) -> dict:
        tensor = self._tensor(name, original)
        selected = tensor[self._selection(tensor, selection, self.limits.max_read_elements)]
        return {"shape": list(selected.shape), "values": selected.float().cpu().tolist()}

    @torch.no_grad()
    def _check_edit_policy(self, name: str, candidate: torch.Tensor):
        name = self._check_layer_policy(name)
        if self.limits.edit_policy == "unrestricted":
            return
        if self.limits.edit_policy != "mit_exp8":
            raise ValueError("Unknown weight edit policy")
        if name in self.protected_parameters:
            raise ValueError(
                f"mit_exp8 policy protects final norm and input/output weights: {name}"
            )
        original = self._tensor(name, original=True).to(candidate.device)
        if torch.equal(original, candidate):
            return
        base, edited = original.double().reshape(-1), candidate.double().reshape(-1)
        norm = torch.dot(base, base)
        if norm > 0:
            scale = torch.dot(base, edited) / norm
            residual = torch.linalg.vector_norm(edited - scale * base)
            delta = torch.linalg.vector_norm(edited - base)
            if residual <= 1e-4 * delta:
                raise ValueError("mit_exp8 policy forbids whole-tensor uniform scaling")

    @torch.no_grad()
    def _commit(
        self, name: str, index, candidate: torch.Tensor, reason: str, operation: str
    ) -> dict:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Every weight edit requires a hypothesis/reason")
        name = self._check_layer_policy(name)
        parameter = self.parameters[name]
        if not parameter.is_floating_point():
            raise ValueError("Only floating point parameters can be edited")
        candidate = candidate.to(device=parameter.device, dtype=parameter.dtype)
        if not torch.isfinite(candidate).all():
            raise ValueError("Edit produces non-finite weights, including after dtype conversion")
        previous = parameter[index].detach().clone()
        changed = torch.count_nonzero(previous != candidate).item()
        if not changed:
            return {"changed_elements": 0, "revision": self.revision}
        first_edit = name not in self.originals
        if first_edit:
            self.originals[name] = parameter.detach().cpu().clone()
        event = {
            "operation": operation,
            "name": name,
            "reason": reason,
            "revision": self.revision + 1,
            "changed_elements": changed,
            "delta_l2": torch.linalg.vector_norm(candidate.double() - previous.double()).item(),
        }
        try:
            parameter[index] = candidate
            self._check_edit_policy(name, parameter)
            append_jsonl(self.root / "edits.jsonl", event)
        except Exception:
            parameter[index] = previous
            if first_edit:
                del self.originals[name]
            raise
        self.revision += 1
        return event

    def edit_weight(
        self,
        name: str,
        operation: str,
        values,
        reason: str,
        selection: list[list[int]] | None = None,
    ) -> dict:
        parameter = self._tensor(name)
        index = self._selection(parameter, selection, self.limits.max_edit_elements)
        current = parameter[index].float()
        value = torch.as_tensor(values, dtype=torch.float32, device=current.device)
        if value.ndim and value.shape != current.shape:
            raise ValueError("Values must be scalar or match the selected shape exactly")
        if not torch.isfinite(value).all():
            raise ValueError("Edit values must be finite")
        if operation == "set":
            candidate = value.expand_as(current).clone()
        elif operation == "add":
            candidate = current + value
        elif operation == "scale":
            if (
                self.limits.edit_policy == "mit_exp8"
                and value.numel() == 1
                and current.numel() == parameter.numel()
                and value.item() != 1
            ):
                raise ValueError("mit_exp8 policy forbids whole-tensor uniform scaling")
            candidate = current * value
        else:
            raise ValueError("operation must be set, add or scale")
        return self._commit(name, index, candidate, reason, operation)

    def project_out(
        self, name: str, direction: list[float], columns: list[int], strength: float, reason: str
    ) -> dict:
        weight = self._tensor(name)
        if weight.ndim != 2:
            raise ValueError("Direction removal requires a matrix")
        if (
            not columns
            or len(set(columns)) != len(columns)
            or any(type(c) is not int or not 0 <= c < weight.shape[1] for c in columns)
        ):
            raise ValueError("Supply unique, in-range column indices")
        if len(columns) * weight.shape[0] > self.limits.max_edit_elements:
            raise ValueError("Edit exceeds max_edit_elements")
        vector = torch.as_tensor(direction, dtype=torch.float32, device=weight.device)
        if vector.shape != (weight.shape[0],) or not torch.isfinite(vector).all():
            raise ValueError("Direction must be a finite vector matching matrix rows")
        norm = torch.linalg.vector_norm(vector)
        if norm <= 0 or not torch.isfinite(norm) or not math.isfinite(strength):
            raise ValueError("Direction must be nonzero and strength must be finite")
        vector = vector / norm
        index = (slice(None), columns)
        selected = weight[index].float()
        candidate = selected - strength * vector[:, None] * (vector @ selected)[None, :]
        return self._commit(name, index, candidate, reason, "project_out")

    def rank_one_update(
        self,
        name: str,
        left: list[float],
        right: list[float],
        strength: float,
        reason: str,
        selection: list[list[int]] | None = None,
    ) -> dict:
        weight = self._tensor(name)
        if weight.ndim != 2:
            raise ValueError("Rank-one updates require a matrix")
        index = self._selection(weight, selection, self.limits.max_edit_elements)
        selected = weight[index].float()
        u = torch.as_tensor(left, dtype=torch.float32, device=weight.device)
        v = torch.as_tensor(right, dtype=torch.float32, device=weight.device)
        if u.shape != (selected.shape[0],) or v.shape != (selected.shape[1],):
            raise ValueError("Factor lengths must match the selected matrix")
        candidate = selected + strength * torch.outer(u, v)
        return self._commit(name, index, candidate, reason, "rank_one_update")

    def changed_names(self) -> list[str]:
        return [
            name
            for name, original in self.originals.items()
            if not torch.equal(self.parameters[name].detach().cpu(), original)
        ]

    @torch.no_grad()
    def reset(self, name: str | None = None) -> dict:
        names = list(self.originals) if name is None else [self._name(name)]
        for key in names:
            self._check_layer_policy(key)
        for key in names:
            if key in self.originals:
                self.parameters[key].copy_(self.originals[key])
        self.revision += 1
        append_jsonl(self.root / "edits.jsonl", {"operation": "reset", "names": names})
        return {"revision": self.revision, "edited_weights": self.changed_names()}

    def _checkpoint_path(self, checkpoint_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", checkpoint_id):
            raise ValueError("Checkpoint ID must be 1..64 alphanumeric, underscore or hyphen")
        return self.root / "checkpoints" / checkpoint_id

    def checkpoint(self, checkpoint_id: str) -> dict:
        path = self._checkpoint_path(checkpoint_id)
        names = self.changed_names()
        for name in names:
            self._check_layer_policy(name)
        path.mkdir(parents=True, exist_ok=False)
        tensors = {name: self.parameters[name].detach().cpu().contiguous() for name in names}
        save_file(tensors, path / "weights.safetensors")
        manifest = {
            "format_version": 1,
            "identity": self.identity,
            "base_fingerprint": self.base_fingerprint,
            "aliases": self.aliases,
            "architecture": self.architecture,
            "original_hashes": {name: tensor_hash(self.originals[name]) for name in names},
            "weights_sha256": file_hash(path / "weights.safetensors"),
            "revision": self.revision,
            "edited_weights": names,
            "write_policy": self.write_policy(),
        }
        write_json(path / "manifest.json", manifest)
        return {"checkpoint_id": checkpoint_id, "path": str(path), "edited_weights": names}

    @torch.no_grad()
    def load_checkpoint(self, path: Path) -> dict:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        if manifest["identity"] != self.identity or manifest["architecture"] != self.architecture:
            raise ValueError("Checkpoint model identity, shapes or dtypes do not match")
        if manifest.get("base_fingerprint") != self.base_fingerprint:
            raise ValueError("Checkpoint was created against different base weights")
        if manifest.get("aliases") != self.aliases:
            raise ValueError("Checkpoint parameter tying differs from this model")
        if file_hash(path / "weights.safetensors") != manifest["weights_sha256"]:
            raise ValueError("Checkpoint weights checksum mismatch")
        tensors = load_file(path / "weights.safetensors", device="cpu")
        if set(tensors) != set(manifest["edited_weights"]):
            raise ValueError("Checkpoint tensor names do not match manifest")
        for name, tensor in tensors.items():
            if (
                name not in self.parameters
                or list(tensor.shape) != self.architecture[name]["shape"]
            ):
                raise ValueError(f"Invalid checkpoint tensor: {name}")
            if (
                str(tensor.dtype) != self.architecture[name]["dtype"]
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Invalid checkpoint dtype/values: {name}")
            if tensor_hash(self._tensor(name, original=True)) != manifest["original_hashes"][name]:
                raise ValueError(f"Checkpoint base weights differ: {name}")
            self._check_edit_policy(name, tensor)
        # Validate the reset portion before changing originals or any live parameter.
        for name in self.originals:
            self._check_layer_policy(name)
        for name in tensors:
            if name not in self.originals:
                self.originals[name] = self.parameters[name].detach().cpu().clone()
        self.reset()
        for name, tensor in tensors.items():
            self.parameters[name].copy_(tensor)
        self.revision += 1
        append_jsonl(
            self.root / "edits.jsonl",
            {"operation": "load_checkpoint", "path": str(path), "revision": self.revision},
        )
        return {"revision": self.revision, "edited_weights": self.changed_names()}

    def restore(self, checkpoint_id: str) -> dict:
        return self.load_checkpoint(self._checkpoint_path(checkpoint_id))

    @contextmanager
    def original_weights(self):
        saved = {
            name: self.parameters[name].detach().cpu().clone() for name in self.changed_names()
        }
        for name in saved:
            self._check_layer_policy(name)
        with torch.no_grad():
            try:
                for name in saved:
                    self.parameters[name].copy_(self.originals[name])
                yield
            finally:
                for name in saved:
                    self._check_layer_policy(name)
                for name, tensor in saved.items():
                    self.parameters[name].copy_(tensor)
