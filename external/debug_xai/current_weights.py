"""Verify and apply immutable EvoDAG tensors to an independently loaded base."""

import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(model):
    result = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest = hashlib.sha256()
        for chunk in parameter.detach().reshape(-1).split(1024 * 1024):
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        result.update(name.encode())
        result.update(digest.hexdigest().encode())
    return result.hexdigest()


@torch.no_grad()
def apply_parent(model, manifest, blob_root, candidate_id):
    components = json.loads(Path(manifest).read_text())
    canonical = json.dumps(components, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    actual_id = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
    if actual_id != candidate_id:
        raise ValueError("Current-parent candidate checksum mismatch")
    parameters = dict(model.named_parameters())
    if set(components) != set(parameters) | {"__base_fingerprint__"}:
        raise ValueError("Current-parent map must cover exactly all canonical parameters")
    base = fingerprint(model)
    if components["__base_fingerprint__"] != base:
        raise ValueError("Attribution base weights differ from the editing base")
    changed = {}
    for name, parameter in parameters.items():
        digest = components[name]
        if digest == "base":
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError("Invalid parent tensor identity")
        path = Path(blob_root) / (digest[7:] + ".safetensors")
        if file_hash(path) != digest[7:]:
            raise ValueError("Current-parent tensor checksum mismatch")
        values = load_file(path)
        if set(values) != {"value"}:
            raise ValueError("Parent tensor blob must contain exactly value")
        tensor = values["value"]
        if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
            raise ValueError("Parent tensor shape or dtype mismatch")
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite parent tensor")
        parameter.copy_(tensor)
        changed[name] = digest
    return {
        "candidate_id": actual_id,
        "base_fingerprint": base,
        "loaded_fingerprint": fingerprint(model) if changed else base,
        "overlays": changed,
        "base_files_modified": False,
    }
