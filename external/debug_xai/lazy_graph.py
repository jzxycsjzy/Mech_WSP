"""Immutable replay receipts for selective graph reconstruction; no model imports."""

import hashlib
import json
import math
import os
from pathlib import Path

APPROVED_SERVER_ROOT = Path(
    os.environ.get("MECH_WSP_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
IDENTITY_FIELDS = (
    "current_parent", "exact_input_ids", "target", "contrast", "objective", "score",
    "model_path", "model_config_sha256", "model_weights_sha256", "tokenizer_file_sha256",
    "implementation_sha256", "source_manifest_sha256", "dtype", "device", "actual_dtype",
    "actual_device", "lrp_rule", "attention_implementation", "granularity", "environment",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def replay_identity(metadata):
    return {key: metadata[key] for key in IDENTITY_FIELDS}


def validate_replay_identity(metadata, expected):
    actual = replay_identity(metadata)
    for key in IDENTITY_FIELDS:
        if key == "score":
            same = math.isclose(actual[key], expected[key], rel_tol=0.0001, abs_tol=0.001)
        else:
            same = actual[key] == expected[key]
        if not same:
            raise ValueError(f"Lazy graph replay identity mismatch: {key}")


def write_reconstruction_recipe(directory, request, metadata, worker_python):
    """The enclosing worker manifest seals this recipe and its candidate snapshot."""
    request = json.loads(json.dumps(request, default=str))
    identity = replay_identity(metadata)
    recipe = {
        "schema": "debug-xai.immutable-reconstruction.v1", "request": request,
        "request_sha256": digest(request), "identity": identity,
        "identity_sha256": digest(identity), "worker_python": str(worker_python),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    path = Path(directory) / "reconstruction.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(recipe, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return recipe


def load_reconstruction_recipe(directory, metadata):
    directory = Path(directory).resolve()
    recipe = json.loads((directory / "reconstruction.json").read_text())
    if (recipe.get("schema") != "debug-xai.immutable-reconstruction.v1"
            or recipe["request_sha256"] != digest(recipe["request"])
            or recipe["identity_sha256"] != digest(recipe["identity"])):
        raise ValueError("Invalid immutable reconstruction recipe checksum")
    validate_replay_identity(metadata, recipe["identity"])
    request = recipe["request"]
    if (request["exact_input_ids"] != metadata["exact_input_ids"]
            or request["target_token_id"] != metadata["target"]["id"]
            or request.get("contrast_token_id") != (metadata["contrast"] or {}).get("id")
            or request["candidate_id"] != metadata["current_parent"]["candidate_id"]
            or request["dtype"] != metadata["dtype"] or request["device"] != metadata["device"]
            or Path(request["model"]).resolve() != Path(metadata["model_path"]).resolve()
            or Path(request["parent_manifest"]).resolve() != directory / "candidate.json"):
        raise ValueError("Reconstruction request does not match the immutable graph identity")
    if not Path(recipe["worker_python"]).is_absolute():
        raise ValueError("Replay worker Python must be an absolute recorded path")
    return recipe


def validate_replay_paths(request, graph_path, code_root, worker_python, *, approved_root=None):
    """All server replay inputs/outputs and interpreter must stay in the approved root."""
    if approved_root is None:
        if os.name == "nt":
            return  # Local pure artifact tests only; Windows never launches the graph worker.
        approved_root = APPROVED_SERVER_ROOT
    approved_root = Path(approved_root).resolve()
    # A venv interpreter commonly symlinks to the system executable. Its entry
    # point and containing environment must be approved; resolving the executable
    # itself would incorrectly reject every ordinary Python virtual environment.
    python_path = Path(worker_python)
    if (not python_path.is_absolute()
            or not python_path.parent.resolve().is_relative_to(approved_root)):
        raise ValueError("Lazy graph interpreter must remain within the approved server root")
    paths = [graph_path, code_root]
    paths.extend(request[name] for name in ("model", "parent_manifest", "blob_root"))
    for value in paths:
        path = Path(value)
        if not path.is_absolute() or not path.resolve().is_relative_to(approved_root):
            raise ValueError(f"Lazy graph path must remain within the approved server root: {path}")
