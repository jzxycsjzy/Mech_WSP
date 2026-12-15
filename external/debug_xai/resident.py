"""Request-scoped AttnLRP on the authoritative, resident Transformers model.

Construct once on the untouched base, before checkout or editing. Only editable
base matrices are retained on CPU. Other parameters retain hashes, not copies.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from threading import RLock
from types import MappingProxyType

import torch
from safetensors.torch import load_file

from . import adapter


def _tensor_hash(tensor):
    result = hashlib.sha256()
    for chunk in tensor.detach().reshape(-1).split(1024 * 1024):
        result.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def _fingerprint(hashes):
    result = hashlib.sha256()
    for name, checksum in hashes.items():
        result.update(name.encode())
        result.update(checksum.encode())
    return result.hexdigest()


def _version(parameter):
    return (id(parameter), parameter.data_ptr(), parameter._version,
            tuple(parameter.shape), str(parameter.dtype), str(parameter.device))


class ResidentAttributor:
    def __init__(self, model, tokenizer, model_path, allowed_layers=(12, 13, 14), *, lock=None):
        self.model, self.tokenizer = model, tokenizer
        self.model_path = Path(model_path).resolve()
        if model.config.model_type != "qwen3" or not self.model_path.is_dir():
            raise ValueError("Resident attribution requires a local dense Qwen3 base model")
        if getattr(model.config, "_attn_implementation", None) != "eager":
            raise ValueError("Shared AttnLRP requires eager Transformers attention")
        if (not allowed_layers or any(type(layer) is not int or layer < 0
                                      or layer >= model.config.num_hidden_layers
                                      for layer in allowed_layers)
                or len(set(allowed_layers)) != len(allowed_layers)):
            raise ValueError("Invalid resident editable layer scope")
        self.lock = lock if lock is not None else RLock()
        self.allowed_layers = frozenset(allowed_layers)
        self._parameters = dict(model.named_parameters())
        self._editable = frozenset(
            name for name in self._parameters
            if (match := re.match(r"^model\.layers\.(\d+)\.", name))
            and int(match.group(1)) in self.allowed_layers
        )
        self._hash_cache = {}
        with torch.inference_mode(False), torch.no_grad():
            hashes = {name: self._parameter_hash(name) for name in self._parameters}
            self._base_originals = {name: self._parameters[name].detach().cpu().clone()
                                    for name in self._editable}
        self.base_parameter_hashes = MappingProxyType(hashes)
        self.base_fingerprint = _fingerprint(hashes)
        self._model_files = tuple(sorted(self.model_path.glob("*.safetensors")))
        self._model_file_stats = {path: (path.stat().st_size, path.stat().st_mtime_ns)
                                  for path in self._model_files}
        self.model_weights_sha256 = MappingProxyType({path.name: adapter._sha256(path)
                                                      for path in self._model_files})
        model.eval()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        adapter.patch_qwen3()

    def _parameter_hash(self, name):
        parameter = self._parameters[name]
        version = _version(parameter)
        cached = self._hash_cache.get(name)
        if cached is None or cached[0] != version:
            cached = (version, _tensor_hash(parameter))
            self._hash_cache[name] = cached
        return cached[1]

    def _current_hashes(self):
        actual = dict(self.model.named_parameters())
        if actual.keys() != self._parameters.keys() or any(
            actual[name] is not parameter for name, parameter in self._parameters.items()
        ):
            raise ValueError("Resident model Parameter topology changed")
        result = {name: self._parameter_hash(name) for name in self._parameters}
        for name in result:
            if name not in self._editable and result[name] != self.base_parameter_hashes[name]:
                raise ValueError(f"Live parameter changed outside the editable scope: {name}")
        return result

    def _validate_model_files(self):
        if tuple(sorted(self.model_path.glob("*.safetensors"))) != self._model_files:
            raise ValueError("Resident base checkpoint files changed")
        for path, expected in self._model_file_stats.items():
            actual = (path.stat().st_size, path.stat().st_mtime_ns)
            if actual != expected:
                # Fail closed instead of silently adopting a different on-disk base.
                raise ValueError("Resident base checkpoint files changed")

    def _candidate(self, request):
        if not request.parent_manifest or not request.blob_root or not request.candidate_id:
            raise ValueError(
                "Resident attribution requires an immutable candidate manifest and blobs"
            )
        components = json.loads(Path(request.parent_manifest).read_text())
        canonical = json.dumps(components, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        identity = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
        if identity != request.candidate_id:
            raise ValueError("Current-parent candidate checksum mismatch")
        if set(components) != set(self._parameters) | {"__base_fingerprint__"}:
            raise ValueError("Current-parent map must cover exactly all canonical parameters")
        if components["__base_fingerprint__"] != self.base_fingerprint:
            raise ValueError("Attribution base weights differ from the resident editing base")
        overlays, tensors = {}, {}
        hashes = dict(self.base_parameter_hashes)
        for name, parameter in self._parameters.items():
            digest = components[name]
            if digest == "base":
                continue
            if name not in self._editable:
                raise ValueError(f"Candidate overlay is outside the editable scope: {name}")
            if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                raise ValueError("Invalid parent tensor identity")
            path = Path(request.blob_root) / (digest[7:] + ".safetensors")
            if adapter._sha256(path) != digest[7:]:
                raise ValueError("Current-parent tensor checksum mismatch")
            values = load_file(path, device="cpu")
            if set(values) != {"value"}:
                raise ValueError("Parent tensor blob must contain exactly value")
            tensor = values["value"]
            if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                raise ValueError("Parent tensor shape or dtype mismatch")
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite parent tensor")
            tensors[name] = tensor
            hashes[name] = _tensor_hash(tensor)
            overlays[name] = digest
        return hashes, tensors, {
            "candidate_id": identity, "base_fingerprint": self.base_fingerprint,
            "loaded_fingerprint": _fingerprint(hashes), "overlays": overlays,
            "base_files_modified": False,
        }

    def _clear_request_state(self):
        self.model.zero_grad(set_to_none=True)
        for layer in self.model.model.layers:
            if hasattr(layer, "output"):
                del layer.output
            norm = layer.post_attention_layernorm
            if hasattr(norm, "mid_activation"):
                del norm.mid_activation

    def attribute(self, request, *, output_dir):
        """Export one immutable objective, restoring the caller's exact weights afterward."""
        with self.lock, torch.inference_mode(False), torch.enable_grad():
            saved, caller_hashes = {}, None
            previous_config = (self.model.config.use_cache, self.model.config.return_dict)
            try:
                if Path(request.model).resolve() != self.model_path:
                    raise ValueError("Resident attribution model path differs from the request")
                if (torch.device(request.device) != self.model.device
                        or getattr(torch, request.dtype) != self.model.dtype):
                    raise ValueError(
                        "Resident attribution device or dtype differs from the request"
                    )
                self._validate_model_files()
                caller_hashes = self._current_hashes()
                desired, overlays, parent = self._candidate(request)
                with torch.no_grad():
                    for name in self._editable:
                        if caller_hashes[name] == desired[name]:
                            continue
                        parameter = self._parameters[name]
                        saved[name] = parameter.detach().cpu().clone()
                        parameter.copy_(
                            overlays[name] if name in overlays else self._base_originals[name]
                        )
                if self._current_hashes() != desired:
                    raise ValueError(
                        "Resident candidate application did not reproduce the requested weights"
                    )
                return adapter._attribute(
                    request, output_dir=Path(output_dir), model=self.model,
                    tokenizer=self.tokenizer,
                    current_parent=parent, model_weights_sha256=self.model_weights_sha256,
                )
            finally:
                try:
                    self._clear_request_state()
                finally:
                    try:
                        with torch.no_grad():
                            for name, tensor in saved.items():
                                self._parameters[name].copy_(tensor)
                        if caller_hashes is not None and any(
                            self._parameter_hash(name) != caller_hashes[name] for name in saved
                        ):
                            raise RuntimeError(
                                "Resident attribution did not restore the caller's weights"
                            )
                    finally:
                        self.model.config.use_cache, self.model.config.return_dict = previous_config
