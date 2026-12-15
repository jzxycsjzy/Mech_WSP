#!/usr/bin/env python3
"""Evaluate frozen BOTH-scope controls with the original exact generation protocol."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import traceback

sys.dont_write_bytecode = True

ROOT = Path("/data/rongyuan/lrp_model_editing")
OUT = ROOT / "runs/middle3_random_columns_20261204"
STUDY = ROOT / "runs/midlayer_lrp_study_20261202"
PILOT = STUDY / "arms/middle3/pilot"
CODE = STUDY / "code/src"
MODEL = ROOT / "models/Qwen3-0.6B"
OFFICIAL = ROOT / "data/ifeval/official"
NLTK = ROOT / "data/nltk"
CANDIDATE = "sha256:462562f4c31c91f0b69c6798cef18ff82524cdf8c98ffdfb6e042ed55f204c0f"
ORIGINAL = "sha256:59ebecab725a493a971503c18b11dc78b306eaffbd0702fd466a2a87ab176c7e"
CHECKPOINT = PILOT / "runtime/checkpoints/selected-462562f4c31c91f0"
OVERLAY = CHECKPOINT / "weights.safetensors"
OVERLAY_SHA256 = "9fdab7a581683c41bf088aefcf4e45bfff88d245f06f9504681143f6a959c86b"
BASE_FINGERPRINT = "2e145d188db11dc76ec9a6add9f4af67b54dee060ac23409e03744a25193010b"
L12, L13 = (f"model.layers.{layer}.mlp.down_proj.weight" for layer in (12, 13))
CONDITION_ORDER = ("base", "edited", *(f"columns_random_{seed:02d}" for seed in range(3)))
CONTROL_SEEDS = (2026120410, 2026120411, 2026120412)
SOURCE_TENSOR_SHA256 = "8c7e64a8b6189c23e5baaace7591f65b3a89216c9b64ef7ceab41bdabd181a78"
CONDITIONS = {name: (() if name == "base" else (L12, L13)) for name in CONDITION_ORDER}
PREFLIGHT = (("train", "1000497"), ("test", "2825"))
STAGES = ("preflight", "full")
N_CASES = {"train": 21, "test": 162}
MAX_NEW_TOKENS = 2048
THREADS = 4
SEED = 0
GPU_FRACTION = 0.17
QUALITY_NOTE = "Mechanical degeneration indicators, not a complete semantic-quality judge."
HISTORICAL = {
    STUDY / "protocol.json": "c68163d26292d3b7d1e6d1aea2a5c8988aec82aa21e75b6f9ca774269a02d840",
    STUDY / "pilot.jsonl": "ddc5791632dd89d89ac74c16f6522a748e9468bbe047762fe5818a4d09b00c8b",
    PILOT / "comparison/before.json": "7b70d3fb2569273aa3d8394aeec97a9fd9c6457c36ebdaca20a47deef08cee95",
    PILOT / "comparison/after.json": "dbd921be3690ebdbb1e7cd7f60cf571f05caf1d6e4599e07d8c364464c1f00ab",
    PILOT / "training_comparison.json": "ed9601d54de959a640c4134a57db3994a4e67d7be8705d2645baad4e0953e83a",
    PILOT / "selected_checkpoint.json": "23637b311ff2e3c2de6de2286457078f134db9b0a46edb82b66d5b963d4fd6d8",
    PILOT / "weight_audit.json": "0d3572be2e8ab98e3c0b01ff9c500c74af6c10dab0cd3575736d5fb396df1225",
    PILOT / "base_parameter_hashes.json": "fb2d998e9a25593f26a1d787dc6dc42e8620998822d029793ed372c6ec5760c8",
    PILOT / "resolved/implementation.json": "b4bcd13cf0abc66cbb95d76219dbb3546be613c5ed3cfd6b5a2478cff6f8d002",
    CHECKPOINT / "manifest.json": "f857e88455bf3afb910a6ad1215b213e501213f255bd6c3f1df925e2de3a8d2a",
    OVERLAY: OVERLAY_SHA256,
}
CODE_FILES = (
    "__init__.py", "backends.py", "config.py", "data.py", "evaluation.py",
    "io.py", "quality.py", "weights.py", "evolution/runtime.py",
)
EXPERIMENT_FILES = ("runner.py", "detached.py", "controller.py", "run_env.sh", "summarize.py", "build_controls.py")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def seal(value, field):
    return {**value, field: digest(value)}


def check_seal(value, field):
    if not isinstance(value, dict) or value.get(field) != digest(
        {key: member for key, member in value.items() if key != field}
    ):
        raise ValueError(f"Invalid {field}")


def fsync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_json(path, value, *, replace=False, staging_dir=None):
    # All production writes hold the relevant experiment or worker lock.
    fd, filename = tempfile.mkstemp(prefix=".write-", dir=staging_dir or path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write((canonical(value) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            os.rename(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked(path):
    import fcntl

    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Experiment lock already held: {path}") from error
        yield


def require_file_hash(path, expected, description):
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"Wrong {description} at {path}: expected {expected}, found {actual}")
    return actual


def verify_overlay_file(path):
    return require_file_hash(path, OVERLAY_SHA256, "overlay file")


def verify_parameter_hashes(actual, expected, description):
    if actual != expected:
        different = sorted({name for name in actual.keys() | expected.keys()
                            if actual.get(name) != expected.get(name)})
        raise ValueError(f"{description} parameter hashes disagree: {', '.join(different)}")


def check_protocol(path, expected):
    if path.is_symlink():
        raise ValueError(f"Unexpected protocol symlink: {path}")
    actual = read_json(path)
    check_seal(actual, "protocol_sha256")
    if canonical(actual) != canonical(expected):
        raise ValueError("protocol.json differs from the frozen source protocol")
    return actual


def stage_cases(cases, stage):
    if stage == "full":
        return cases
    if stage != "preflight":
        raise ValueError(f"Unknown stage: {stage}")
    index = {(row["split"], row["case_id"]): row for row in cases}
    return [index[key] for key in PREFLIGHT]


def is_token_list(value):
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def validate_generation(generation, case_id):
    if generation["case_id"] != case_id:
        raise ValueError("Wrong generation.case_id")
    ids = generation["token_ids"]
    count = generation["generated_tokens"]
    if type(count) is not int or not is_token_list(ids) or not 1 <= count == len(ids) <= MAX_NEW_TOKENS:
        raise ValueError("Invalid generated_tokens or token_ids")
    reason = generation["finish_reason"]
    if reason not in ("eos", "length") or (reason == "length" and count != MAX_NEW_TOKENS):
        raise ValueError("Invalid finish_reason")
    if not all(isinstance(generation[key], str) for key in ("response", "raw_response", "reasoning")):
        raise ValueError("Wrong generation text types")
    if generation["response"] != generation["raw_response"] or generation["reasoning"]:
        raise ValueError("Generation violates the no-thinking response format")


def validate_score(score, instruction_count):
    for mode in ("strict", "loose"):
        checks = score[f"{mode}_instructions"]
        prompt = score[f"{mode}_prompt"]
        if (
            not isinstance(checks, list)
            or len(checks) != instruction_count
            or any(type(check) is not bool for check in checks)
            or prompt is not all(checks)
        ):
            raise ValueError(f"Invalid {mode} score")


def validate_model_input(model_input):
    ids = model_input["input_token_ids"]
    mask = model_input["attention_mask"]
    if (
        not is_token_list(ids) or not ids or not is_token_list(mask)
        or mask != [1] * len(ids)
        or not isinstance(model_input["rendered_prompt"], str)
        or not model_input["rendered_prompt"]
    ):
        raise ValueError("Malformed frozen model_input")


def load_cases(study, pilot):
    old_study = read_json(study / "protocol.json")
    training = read_json(pilot / "training_comparison.json")
    if (
        old_study["base_fingerprint"] != BASE_FINGERPRINT
        or training["original"]["candidate_id"] != ORIGINAL
        or training["selected"]["candidate_id"] != CANDIDATE
    ):
        raise ValueError("Historical model identity differs from fixed protocol")
    dataset_path = study / "pilot.jsonl"
    require_file_hash(dataset_path, old_study["dataset_sha256"], "historical dataset")
    dataset = {}
    for line in dataset_path.read_bytes().splitlines():
        if not line.strip():
            continue
        source = json.loads(line, object_pairs_hook=_unique_keys)
        case_id = str(source["key"])
        if case_id in dataset:
            raise ValueError(f"Duplicate dataset case ID: {case_id}")
        dataset[case_id] = source

    historical = {
        "train": (training["original"]["records"], training["selected"]["records"]),
        "test": (
            read_json(pilot / "comparison/before.json"),
            read_json(pilot / "comparison/after.json"),
        ),
    }
    cases, seen = [], set()
    for split, (before, after) in historical.items():
        expected = old_study["splits"][split]
        if len(expected) != N_CASES[split]:
            raise ValueError(f"Unexpected historical {split} case count")
        for rows in (before, after):
            if [row["case_id"] for row in rows] != expected:
                raise ValueError(f"Historical {split} case order or membership changed")
        for left, right in zip(before, after, strict=True):
            case_id = left["case_id"]
            if not isinstance(case_id, str) or re.fullmatch(r"[0-9]+", case_id) is None:
                raise ValueError(f"Unsafe historical case ID: {case_id!r}")
            if case_id in seen:
                raise ValueError(f"Duplicate historical case ID: {case_id}")
            seen.add(case_id)
            row = {key: left[key] for key in ("case_id", "input", "case_fingerprint", "model_input")}
            if (
                canonical(row["input"]) != canonical(dataset[case_id])
                or row["case_fingerprint"] != digest(row["input"])
                or any(canonical(right[key]) != canonical(value) for key, value in row.items())
            ):
                raise ValueError(f"Original and selected inputs do not align for {split}/{case_id}")
            validate_model_input(row["model_input"])
            references = {}
            for condition, source in (("base", left), ("both", right)):
                validate_generation(source["generation"], case_id)
                validate_score(source["score"], len(row["input"]["instruction_id_list"]))
                references[condition] = {key: source[key] for key in ("generation", "score")}
            cases.append({**row, "split": split, "historical": references})
    preflight_test = stage_cases(cases, "preflight")[1]["historical"]
    if preflight_test["base"]["generation"]["token_ids"] == preflight_test["both"]["generation"]["token_ids"]:
        raise ValueError("Fixed preflight test case does not cover a historical generation change")
    return cases


def reproduction(record, case, condition):
    reference = {"base": "base", "edited": "both"}.get(condition)
    if reference is None:
        return None
    historical = case["historical"][reference]
    return {
        key: canonical(record[section][key]) == canonical(historical[section][key])
        for section in ("generation", "score")
        for key in historical[section]
        if key != "case_id"
    }


def quality_indicators(record, flags):
    generation = record["generation"]
    return {
        "empty_response": not generation["response"].strip(),
        "length_limit": generation["finish_reason"] == "length",
        "flags": flags,
        "note": QUALITY_NOTE,
    }


def validate_record(record, case, stage, condition, protocol_sha, audit_sha, verify_output=None):
    check_seal(record, "record_sha256")
    expected = {
        **{key: case[key] for key in ("case_id", "split", "case_fingerprint", "input", "model_input")},
        "stage": stage,
        "condition": condition,
        "protocol_sha256": protocol_sha,
        "model_audit_sha256": audit_sha,
    }
    for key, value in expected.items():
        if canonical(record.get(key)) != canonical(value):
            raise ValueError(f"Wrong record {key}")
    validate_generation(record["generation"], case["case_id"])
    validate_score(record["score"], len(case["input"]["instruction_id_list"]))
    if record.get("response_lines") != record["generation"]["response"].splitlines():
        raise ValueError("Wrong response_lines")
    quality = record["quality_indicators"]
    flags = quality["flags"]
    if (
        not isinstance(flags, list)
        or any(not isinstance(flag, str) for flag in flags)
        or canonical(quality) != canonical(quality_indicators(record, flags))
    ):
        raise ValueError("Invalid quality_indicators")
    expected_reproduction = reproduction(record, case, condition)
    if canonical(record["historical_reproduction"]) != canonical(expected_reproduction):
        raise ValueError("Invalid historical_reproduction flags")
    if expected_reproduction is not None and not all(expected_reproduction.values()):
        discrepancies = [key for key, matches in expected_reproduction.items() if not matches]
        raise ValueError(f"Failed historical reproduction: {', '.join(discrepancies)}")
    if verify_output is not None:
        verify_output(record)


def record_name(case):
    return f"{case['split']}__{case['case_id']}.json"


def scan_records(directory, cases, stage, condition, protocol_sha, audit_sha, *,
                 require_complete=False, verify_output=None):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Missing or invalid records directory: {directory}")
    expected = {record_name(case): case for case in cases}
    if len(expected) != len(cases):
        raise ValueError("Duplicate expected record filename")
    entries = {path.name: path for path in directory.iterdir()}
    extra = sorted(entries.keys() - expected.keys())
    if extra:
        raise ValueError(f"Found unexpected record filenames: {', '.join(extra)}")
    missing = [name for name in expected if name not in entries]
    if require_complete and missing:
        raise ValueError(f"Records missing: {', '.join(missing)}")
    answers = {}
    for name, case in expected.items():
        if name not in entries:
            continue
        path = entries[name]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid record path: {path}")
        row = read_json(path)
        try:
            validate_record(row, case, stage, condition, protocol_sha, audit_sha, verify_output)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
        answers[name] = row["record_sha256"]
    return answers


def source_file(path):
    if not path.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError(f"Source resolves outside project root: {path}")
    return file_hash(path)


def add_source_files(sources, files):
    for path in files:
        sources[path.relative_to(ROOT).as_posix()] = source_file(path)


def load_weights_metadata():
    selection = read_json(PILOT / "selected_checkpoint.json")
    manifest = read_json(CHECKPOINT / "manifest.json")
    base = read_json(PILOT / "base_parameter_hashes.json")
    audit = read_json(PILOT / "weight_audit.json")
    edited = {row["name"]: row["sha256"] for row in audit["changed"]}
    if (
        selection["candidate_id"] != CANDIDATE
        or selection["full_model"] is not False
        or selection["checkpoint"] != str(CHECKPOINT)
        or selection["base_model"] != str(MODEL)
        or manifest["identity"] != str(MODEL)
        or selection["base_fingerprint"] != BASE_FINGERPRINT
        or manifest["base_fingerprint"] != BASE_FINGERPRINT
        or manifest["weights_sha256"] != OVERLAY_SHA256
        or selection["edited_weights"] != [L12, L13]
        or manifest["edited_weights"] != [L12, L13]
        or len(audit["changed"]) != 2 or set(edited) != {L12, L13}
        or audit["parameters_checked"] != len(base)
        or audit["out_of_range_changed"] != 0
        or set(base) != set(manifest["architecture"])
        or manifest["original_hashes"] != {name: base[name] for name in edited}
        or any(base[name] == sha for name, sha in edited.items())
    ):
        raise ValueError("Selected checkpoint, base hashes, and historical audit disagree")
    return {
        "candidate_id": CANDIDATE,
        "base_fingerprint": BASE_FINGERPRINT,
        "overlay_sha256": OVERLAY_SHA256,
        "base_parameter_hashes": base,
        "edited_parameter_hashes": edited,
        "architecture": manifest["architecture"],
        "aliases": manifest["aliases"],
    }


def control_path(out, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("Invalid control tensor path")
    posix = PurePosixPath(relative)
    if (posix.is_absolute() or ".." in posix.parts or "\\" in relative
            or ":" in relative or posix.parts[0] != "controls"
            or posix.suffix != ".safetensors" or posix.as_posix() != relative):
        raise ValueError(f"Invalid control tensor path: {relative}")
    path = out / relative
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != out.parent):
        raise ValueError(f"Unexpected control tensor path symlink: {relative}")
    if not path.resolve(strict=True).is_relative_to(out.resolve(strict=True)):
        raise ValueError(f"Invalid control tensor path: {relative}")
    return path


def validate_controls(controls, out, weights):
    if (not isinstance(controls, dict) or controls.get("schema") != "middle3-random-columns-controls/v1"
            or controls.get("condition_order") != list(CONDITION_ORDER)
            or controls.get("seeds") != list(CONTROL_SEEDS)
            or not isinstance(controls.get("conditions"), dict)
            or set(controls["conditions"]) != set(CONDITION_ORDER)):
        raise ValueError("Control condition names, order or seeds differ from the approved column experiment")
    verify_control_sources(controls, out)
    base = weights["base_parameter_hashes"]
    edited = {**base, **weights["edited_parameter_hashes"]}
    for condition in CONDITION_ORDER:
        control = controls["conditions"][condition]
        if not isinstance(control, dict) or not isinstance(control.get("norms"), dict):
            raise ValueError(f"Missing control norm audit: {condition}")
        if set(control["norms"]) != set(CONDITIONS[condition]):
            raise ValueError(f"Control norm audit has wrong parameter scope: {condition}")
        family = "base" if condition == "base" else "real" if condition == "edited" else "column_permutation"
        seed = CONTROL_SEEDS[int(condition[-2:])] if family == "column_permutation" else None
        if control.get("family") != family or control.get("seed") != seed:
            raise ValueError(f"Control family or seed differs from the frozen column experiment: {condition}")
        for name, audit in control["norms"].items():
            validate_norm_spec(audit, f"{condition}/{name}")
            reference = controls["conditions"]["edited"]["norms"].get(name)
            if (not isinstance(reference, dict)
                    or audit["expected_frobenius"] != reference.get("expected_frobenius")):
                raise ValueError(f"Control norm differs from the edited reference: {condition}/{name}")
            if (audit.get("shape") != [1024, 3072] or audit.get("changed_columns") != 128
                    or len(audit["support_columns"]) != 128 or audit["support_columns"][-1] >= 3072):
                raise ValueError(f"Control must change exactly 128 columns in the fixed shape: {condition}/{name}")
            if family == "column_permutation":
                validate_mapping_spec(audit, reference["support_columns"], 3072, f"{condition}/{name}")
                if audit.get("seed") != seed or audit.get("subseed") != column_subseed(seed, name):
                    raise ValueError(f"Control mapping seed differs from the frozen seed: {condition}/{name}")
        parameters = control.get("parameter_hashes")
        if (not isinstance(parameters, dict) or set(parameters) != set(base)
                or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                       for value in parameters.values())):
            raise ValueError(f"Control parameter hashes do not cover the complete model: {condition}")
        changed = {name for name in base if parameters[name] != base[name]}
        if changed != set(CONDITIONS[condition]):
            raise ValueError(f"Control changes unedited parameters or lacks a requested change outside its scope: {condition}")
        if condition == "base":
            if control.get("tensor_file") is not None or control.get("tensor_sha256") is not None:
                raise ValueError("Base control must not load an overlay")
        else:
            expected = control.get("tensor_sha256")
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
                raise ValueError(f"Invalid control tensor file SHA256: {condition}")
            require_file_hash(control_path(out, control.get("tensor_file")), expected, "control tensor")
        if condition == "edited" and parameters != edited:
            raise ValueError("Control edited anchor does not reproduce the selected checkpoint")
    # Ensure even optional factory metadata is finite, canonical JSON.
    canonical(controls)
    return controls


def verify_control_sources(controls, out):
    source = controls.get("source_audit")
    if not isinstance(source, dict):
        raise ValueError("Missing independent control source audit")
    if source.get("artifact_sha256") != SOURCE_TENSOR_SHA256:
        raise ValueError("Independent control source artifact identity differs from the accepted audit")
    paths = []
    for key, hash_key, relative in (("path", "sha256", "audit/source.json"),
                                   ("artifact", "artifact_sha256", "audit/audited_tensors.safetensors")):
        expected = source.get(hash_key)
        if (source.get(key) != relative or not isinstance(expected, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected) is None):
            raise ValueError(f"Invalid control source path or hash: {key}")
        path = out / relative
        if (path.is_symlink() or path.parent.is_symlink()
                or not path.resolve(strict=True).is_relative_to(out.resolve(strict=True))):
            raise ValueError(f"Invalid control source path: {relative}")
        require_file_hash(path, expected, "control source")
        paths.append(path)
    return tuple(paths)


def validate_norm_spec(audit, description):
    if not isinstance(audit, dict):
        raise ValueError(f"Missing norm audit: {description}")
    for field in ("effective_frobenius", "expected_frobenius"):
        value = audit.get(field)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {field} norm: {description}")
    tolerance = audit.get("frobenius_relative_tolerance")
    if type(tolerance) not in (float, int) or tolerance != 1e-6:
        raise ValueError(f"Norm tolerance must be the frozen 1e-6: {description}")
    if abs(audit["effective_frobenius"]-audit["expected_frobenius"]) / audit["expected_frobenius"] > tolerance:
        raise ValueError(f"Audited effective norm differs from its reference: {description}")
    columns = audit.get("support_columns")
    if (not isinstance(columns, list) or not columns
            or any(type(index) is not int or index < 0 for index in columns)
            or columns != sorted(set(columns))):
        raise ValueError(f"Invalid support columns: {description}")


def column_subseed(seed, name):
    material = f"middle3-random-columns/v1|column_permutation|{seed}|{name}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") & ((1 << 63)-1)


def validate_mapping_spec(audit, source_columns, n_columns, description):
    source, destination = audit.get("source_columns"), audit.get("destination_columns")
    if (source != source_columns or not source or any(type(index) is not int for index in source)
            or source != sorted(set(source))):
        raise ValueError(f"Control source columns differ from the real reference: {description}")
    if (not isinstance(destination, list) or len(destination) != len(source)
            or any(type(index) is not int or not 0 <= index < n_columns for index in destination)
            or len(set(destination)) != len(destination)
            or audit["support_columns"] != sorted(destination)
            or audit.get("changed_columns") != len(destination)):
        raise ValueError(f"Invalid column permutation destination mapping or support: {description}")
    overlap = sorted(set(source) & set(destination))
    if (audit.get("overlap_columns") != overlap or type(audit.get("overlap_count")) is not int
            or audit["overlap_count"] != len(overlap)):
        raise ValueError(f"Invalid column permutation overlap audit: {description}")
    fixed_points = sum(left == right for left, right in zip(source, destination))
    if type(audit.get("fixed_points")) is not int or audit["fixed_points"] != fixed_points:
        raise ValueError(f"Invalid column permutation fixed-point audit: {description}")
    scale = audit.get("scale")
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Column transport requires one positive finite scale: {description}")
    for field in ("rounding_residual_frobenius", "rounding_residual_relative_frobenius", "rounding_residual_max_abs"):
        value = audit.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid column permutation rounding audit: {description}")
    if {"r_sha256", "k_sha256", "intended_rank"} & set(audit):
        raise ValueError(f"Random direction metadata cannot enter column permutation controls: {description}")


def verify_control_delta(base, target, audit, description):
    """Independently audit the actual FP32 displacement on CPU in FP64."""
    import numpy as np

    validate_norm_spec(audit, description)
    base, target = np.asarray(base), np.asarray(target)
    if (base.dtype != np.float32 or target.dtype != np.float32
            or base.ndim != 2 or base.shape != target.shape
            or not np.isfinite(base).all() or not np.isfinite(target).all()):
        raise ValueError(f"Invalid FP32 control tensors: {description}")
    delta = target.astype(np.float64) - base.astype(np.float64)
    support = np.flatnonzero(np.any(delta != 0.0, axis=0)).tolist()
    if support != audit["support_columns"]:
        raise ValueError(f"Effective control support differs from the frozen columns: {description}")
    outside = sorted(set(range(base.shape[1])) - set(support))
    if not np.array_equal(target[:, outside].view(np.uint32), base[:, outside].view(np.uint32)):
        raise ValueError(f"Control weights outside the support changed bitwise: {description}")
    actual = float(np.linalg.norm(delta))
    if (abs(actual-audit["expected_frobenius"]) / audit["expected_frobenius"] > 1e-6
            or not math.isclose(actual, audit["effective_frobenius"], rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError(f"Effective FP32 control norm differs from its audit: {description}; measured {actual}")
    return {"effective_frobenius": actual, "support_columns": support,
            "nonzero_elements": int(np.count_nonzero(delta))}


def verify_column_permutation(base, target, real_delta, audit, description):
    """Reproduce the exact moved observed values, independently using NumPy."""
    import numpy as np

    measured = verify_control_delta(base, target, audit, description)
    base, target, real_delta = np.asarray(base), np.asarray(target), np.asarray(real_delta)
    if (real_delta.dtype != np.float64 or real_delta.shape != base.shape
            or not np.isfinite(real_delta).all()):
        raise ValueError(f"Invalid real delta for column transport: {description}")
    source = np.flatnonzero(np.any(real_delta != 0.0, axis=0)).tolist()
    real_norm = float(np.linalg.norm(real_delta))
    if not math.isclose(real_norm, audit["expected_frobenius"], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Audited reference norm differs from the measured real delta norm: {description}")
    validate_mapping_spec(audit, source, base.shape[1], description)
    destination = audit["destination_columns"]
    moved = audit["scale"] * real_delta[:, source]
    expected = base.copy()
    expected[:, destination] = (base[:, destination].astype(np.float64) + moved).astype(np.float32)
    if not np.array_equal(expected.view(np.uint32), target.view(np.uint32)):
        raise ValueError(f"Actual column transport differs from the observed values or mapping: {description}")
    residual = target[:, destination].astype(np.float64) - base[:, destination].astype(np.float64) - moved
    residual_norm = float(np.linalg.norm(residual))
    rounding = {"rounding_residual_frobenius": residual_norm,
                "rounding_residual_relative_frobenius": residual_norm / real_norm,
                "rounding_residual_max_abs": float(np.max(np.abs(residual)))}
    for field, value in rounding.items():
        if not math.isclose(value, audit[field], rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError(f"Measured column transport rounding differs from audit: {description}/{field}")
    return {**measured, **rounding}


def load_controls(out, weights):
    path = out / "controls.json"
    if path.is_symlink():
        raise ValueError("Unexpected controls.json symlink")
    return validate_controls(read_json(path), out, weights)


def build_protocol(out):
    sources = {}
    add_source_files(sources, HISTORICAL)
    for path, expected in HISTORICAL.items():
        if sources[path.relative_to(ROOT).as_posix()] != expected:
            raise ValueError(f"Changed frozen historical file: {path}")

    implementation = read_json(PILOT / "resolved/implementation.json")
    code_files = [CODE / "lrp_editing" / name for name in CODE_FILES]
    add_source_files(sources, code_files)
    for path in code_files:
        if sources[path.relative_to(ROOT).as_posix()] != implementation[str(path)]:
            raise ValueError(f"Frozen generation or evaluation source changed: {path}")

    assets = [
        path for path in MODEL.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(MODEL).parts)
        and path.suffix in (".json", ".txt", ".model", ".tiktoken", ".jinja", ".py")
    ]
    required = {MODEL / name for name in ("config.json", "generation_config.json", "tokenizer_config.json")}
    if not required <= set(assets) or not (
        MODEL / "tokenizer.json" in assets
        or {MODEL / "vocab.json", MODEL / "merges.txt"} <= set(assets)
    ):
        raise ValueError("Frozen model config or tokenizer assets are missing")
    add_source_files(sources, assets)

    provenance_file = OFFICIAL / "provenance.json"
    add_source_files(sources, (provenance_file, *(out / name for name in EXPERIMENT_FILES)))
    for relative, expected in read_json(provenance_file)["files"].items():
        path = OFFICIAL / relative
        if not path.resolve().is_relative_to(OFFICIAL.resolve()):
            raise ValueError(f"Official evaluator source escapes its directory: {relative}")
        add_source_files(sources, (path,))
        if sources[path.relative_to(ROOT).as_posix()] != expected:
            raise ValueError(f"Official evaluator changed: {relative}")
    nltk_files = [path for path in NLTK.rglob("*") if path.is_file()]
    if not nltk_files:
        raise ValueError("Frozen local NLTK data are missing")
    add_source_files(sources, nltk_files)
    weights = load_weights_metadata()
    controls = load_controls(out, weights)
    add_source_files(sources, (out / "controls.json",))
    add_source_files(sources, verify_control_sources(controls, out))
    add_source_files(sources, (control_path(out, entry["tensor_file"])
                              for entry in controls["conditions"].values() if entry["tensor_file"]))

    return seal({
        "schema": "middle3-random-columns-generation/v1",
        "candidate_id": CANDIDATE,
        "original_candidate_id": ORIGINAL,
        "base_model": str(MODEL),
        "conditions": {condition: list(names) for condition, names in CONDITIONS.items()},
        "condition_order": list(CONDITION_ORDER),
        "controls": controls,
        "generation": {
            "dtype": "float32", "attention": "eager", "enable_thinking": False,
            "seed": SEED, "threads": THREADS, "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False, "num_beams": 1, "batch_size": 1,
            "deterministic_algorithms": True, "allow_tf32": False,
            "cuda_allocator_fraction": GPU_FRACTION,
        },
        "evaluator": "google-research/instruction_following_eval",
        "preflight": [{"split": split, "case_id": key} for split, key in PREFLIGHT],
        "cases": load_cases(STUDY, PILOT),
        "weights": weights,
        "source_sha256": sources,
    }, "protocol_sha256")


def load_protocol(out):
    return check_protocol(out / "protocol.json", build_protocol(out))


def validate_run_path(out):
    if out.resolve() != OUT or out.absolute() != OUT:
        raise ValueError(f"Output must be the fixed experiment directory: {OUT}")
    if Path.cwd().resolve() != ROOT:
        raise ValueError(f"Run from the project root: {ROOT}")


def durable_mkdir(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected output directory symlink: {path}")
    if not path.is_dir():
        path.mkdir(exist_ok=True)
        fsync_directory(path.parent)


def prepare(out):
    durable_mkdir(out)
    with locked(out / ".prepare.lock"):
        expected = build_protocol(out)
        path = out / "protocol.json"
        if path.exists() or path.is_symlink():
            return check_protocol(path, expected)
        atomic_json(path, expected)
        return expected


def frozen_module(name):
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    module = importlib.import_module(f"lrp_editing.{name}")
    expected = CODE / "lrp_editing" / f"{name}.py"
    if Path(module.__file__).resolve() != expected.resolve():
        raise RuntimeError(f"Unexpected module path for {module.__name__}: {module.__file__}")
    return module


def cache_dir(out):
    return str(out / "temp/huggingface")


def set_local_runtime():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def official_evaluator():
    import nltk

    nltk.data.path[:] = [str(NLTK)]
    return frozen_module("evaluation").OfficialIFEval(str(OFFICIAL), str(NLTK))


def output_verifier(evaluator, tokenizer, eos_ids):
    Case = frozen_module("data").Case
    flags = frozen_module("quality").quality_flags

    def verify(row):
        generation = row["generation"]
        ids = generation["token_ids"]
        if any(token in eos_ids for token in ids[:-1]):
            raise ValueError("Generated tokens continue after an earlier EOS")
        reason = "eos" if ids[-1] in eos_ids else "length"
        if generation["finish_reason"] != reason:
            raise ValueError("finish_reason does not match the final token")
        if generation["raw_response"] != tokenizer.decode(ids, skip_special_tokens=True):
            raise ValueError("raw_response does not match the generated token IDs")
        case = Case.from_dict(row["input"])
        if canonical(evaluator.score(case, generation["response"]).to_dict()) != canonical(row["score"]):
            raise ValueError("Stored score differs from the frozen official evaluator")
        if row["quality_indicators"]["flags"] != flags(row):
            raise ValueError("Stored flags differ from the frozen quality checks")

    return verify


def eos_set(value, tokenizer):
    if value is None:
        value = tokenizer.eos_token_id
    return set(value if isinstance(value, list) else [value])


def cpu_output_verifier(out):
    set_local_runtime()
    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL), cache_dir=cache_dir(out), local_files_only=True, trust_remote_code=False,
    )
    generation = GenerationConfig.from_pretrained(
        str(MODEL), cache_dir=cache_dir(out), local_files_only=True,
    )
    return output_verifier(official_evaluator(), tokenizer, eos_set(generation.eos_token_id, tokenizer))


def expected_parameter_hashes(protocol, condition):
    return dict(protocol["controls"]["conditions"][condition]["parameter_hashes"])


def ordered_parameter_fingerprint(names, hashes):
    if len(names) != len(hashes) or set(names) != set(hashes):
        raise ValueError("Parameter order does not cover the exact model")
    fingerprint = hashlib.sha256()
    for name in names:
        fingerprint.update(name.encode())
        fingerprint.update(hashes[name].encode())
    return fingerprint.hexdigest()


def audit_payload(protocol, stage, condition, base, active, runtime):
    names = list(base)
    control = protocol["controls"]["conditions"][condition]
    return {
        "schema": "middle3-random-columns-model-audit/v1",
        "stage": stage,
        "condition": condition,
        "protocol_sha256": protocol["protocol_sha256"],
        "source_candidate_id": CANDIDATE,
        "source_overlay_sha256": OVERLAY_SHA256,
        "control_manifest_sha256": digest(protocol["controls"]),
        "control_tensor_file": control["tensor_file"],
        "control_tensor_sha256": control["tensor_sha256"],
        "verified_control_norms": control["norms"],
        "applied_parameters": list(CONDITIONS[condition]),
        "parameter_order": names,
        "base_parameter_hashes": base,
        "active_parameter_hashes": active,
        "base_parameter_fingerprint": ordered_parameter_fingerprint(names, base),
        "active_parameter_fingerprint": ordered_parameter_fingerprint(names, active),
        "runtime": runtime,
    }


def check_audit(audit, protocol, stage, condition):
    check_seal(audit, "model_audit_sha256")
    base = protocol["weights"]["base_parameter_hashes"]
    active = expected_parameter_hashes(protocol, condition)
    verify_parameter_hashes(audit["base_parameter_hashes"], base, "Stored base")
    verify_parameter_hashes(audit["active_parameter_hashes"], active, "Stored active")
    names = audit["parameter_order"]
    if ordered_parameter_fingerprint(names, base) != BASE_FINGERPRINT:
        raise ValueError("Stored base parameter order or fingerprint changed")
    runtime = audit["runtime"]
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("Missing audited runtime identity")
    expected = audit_payload(protocol, stage, condition, {name: base[name] for name in names}, active, runtime)
    if canonical(audit) != canonical(seal(expected, "model_audit_sha256")):
        raise ValueError("Stored model audit identity changed")
    return audit


def runtime_identity(torch, allocator):
    packages = ("torch", "transformers", "safetensors", "tokenizers", "nltk", "langdetect", "numpy")
    return {
        "python": sys.version,
        "packages": {name: version(name) for name in packages},
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cuda_allocator_fraction": allocator,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def start_backend(out, protocol, stage, condition):
    set_local_runtime()
    import torch
    from safetensors.torch import load_file

    if not torch.cuda.is_available():
        raise RuntimeError("The fixed generation protocol requires CUDA")
    torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    set_fraction = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    allocator = None
    if set_fraction is not None:
        set_fraction(GPU_FRACTION, device=0)
        allocator = GPU_FRACTION

    config = frozen_module("config")
    backend = frozen_module("backends").TransformersBackend(
        config.ModelConfig(
            name_or_path=str(MODEL), backend="transformers", device="cuda:0",
            dtype="float32", cache_dir=cache_dir(out), local_files_only=True,
        ),
        config.GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, enable_thinking=False, seed=SEED),
    )
    model = backend.model
    if model.config._attn_implementation != "eager" or model.training:
        raise ValueError("The loaded model is not using evaluation-mode eager attention")
    params = dict(model.named_parameters())
    tensor_hash = frozen_module("weights").tensor_hash
    weights = protocol["weights"]
    architecture = {name: {"shape": list(param.shape), "dtype": str(param.dtype)}
                    for name, param in params.items()}
    name_by_id = {id(param): name for name, param in params.items()}
    aliases = {name: name_by_id[id(param)]
               for name, param in model.named_parameters(remove_duplicate=False)}
    if architecture != weights["architecture"] or aliases != weights["aliases"]:
        raise ValueError("Loaded base architecture or parameter aliases changed")

    base = {name: tensor_hash(param) for name, param in params.items()}
    verify_parameter_hashes(base, weights["base_parameter_hashes"], "Loaded base")
    if ordered_parameter_fingerprint(list(base), base) != BASE_FINGERPRINT:
        raise ValueError("Loaded base parameter fingerprint changed")

    # Check the historical real edit's effective support/norm against the
    # untouched loaded base for every worker, including random controls.
    # Thus a self-consistent but incorrect controls.json cannot redefine them.
    verify_overlay_file(OVERLAY)
    reference = load_file(str(OVERLAY), device="cpu")
    verify_parameter_hashes(
        {name: tensor_hash(value) for name, value in reference.items()},
        weights["edited_parameter_hashes"], "Checkpoint overlay",
    )
    base_arrays, real_deltas = {}, {}
    for name, value in reference.items():
        destination = params[name]
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(f"Overlay metadata differs for {name}")
        base_arrays[name] = destination.detach().cpu().numpy()
        verify_control_delta(base_arrays[name], value.numpy(),
            protocol["controls"]["conditions"]["edited"]["norms"][name], f"historical/{name}")
        real_deltas[name] = value.double().numpy() - base_arrays[name].astype("float64")
    del reference

    control = protocol["controls"]["conditions"][condition]
    overlay = {}
    if control["tensor_file"] is not None:
        target = control_path(out, control["tensor_file"])
        require_file_hash(target, control["tensor_sha256"], "control tensor")
        overlay = load_file(str(target), device="cpu")
        expected = {name: control["parameter_hashes"][name] for name in CONDITIONS[condition]}
        verify_parameter_hashes({name: tensor_hash(value) for name, value in overlay.items()},
                                expected, "Control overlay")
        for name, value in overlay.items():
            destination = params[name]
            if destination.shape != value.shape or destination.dtype != value.dtype:
                raise ValueError(f"Control overlay metadata differs for {name}")
            verify_control_delta(base_arrays[name], value.numpy(), control["norms"][name],
                                 f"{condition}/{name}")
            if control["family"] == "column_permutation":
                audit = control["norms"][name]
                generator = torch.Generator(device="cpu").manual_seed(column_subseed(control["seed"], name))
                destination_columns = torch.randperm(3072, generator=generator, device="cpu")[:128].tolist()
                if audit["destination_columns"] != destination_columns:
                    raise ValueError(f"Column mapping differs from the frozen seed draw: {condition}/{name}")
                verify_column_permutation(base_arrays[name], value.numpy(), real_deltas[name], audit,
                                          f"{condition}/{name}")
    with torch.no_grad():
        for name in CONDITIONS[condition]:
            params[name].copy_(overlay[name])
    del overlay, base_arrays, real_deltas

    active = {name: tensor_hash(param) for name, param in model.named_parameters()}
    verify_parameter_hashes(active, expected_parameter_hashes(protocol, condition), "Applied condition")
    audit = seal(audit_payload(protocol, stage, condition, base, active, runtime_identity(torch, allocator)),
                 "model_audit_sha256")
    return backend, tensor_hash, audit


def completion_payload(stage, condition, protocol_sha, audit, answers):
    return {
        "status": "complete",
        "stage": stage,
        "condition": condition,
        "protocol_sha256": protocol_sha,
        "model_audit_sha256": audit["model_audit_sha256"],
        "final_parameter_fingerprint": audit["active_parameter_fingerprint"],
        "cases": len(answers),
        "records": [{"filename": name, "record_sha256": sha} for name, sha in answers.items()],
    }


def check_completion(complete, stage, condition, protocol_sha, audit, answers):
    check_seal(complete, "complete_sha256")
    expected = seal(completion_payload(stage, condition, protocol_sha, audit, answers),
                    "complete_sha256")
    if canonical(complete) != canonical(expected):
        raise ValueError("Stored completion does not match the verified records and model audit")
    return complete


def check_worker_directory(directory):
    if any(path.is_symlink() for path in (directory, directory.parent)):
        raise ValueError(f"Unexpected worker directory symlink: {directory}")
    if (directory / "model_audit_failure.json").exists():
        raise ValueError(f"A persisted post-generation parameter audit failed: {directory}")


def worker_artifact(directory, name):
    path = directory / name
    if path.is_symlink():
        raise ValueError(f"Unexpected worker artifact symlink: {path}")
    return path


def validate_condition(directory, protocol, stage, condition, *, verify_output=None):
    check_worker_directory(directory)
    audit = check_audit(
        read_json(worker_artifact(directory, "model_audit.json")), protocol, stage, condition,
    )
    cases = stage_cases(protocol["cases"], stage)
    protocol_sha = protocol["protocol_sha256"]
    answers = scan_records(directory / "records", cases, stage, condition, protocol_sha,
                           audit["model_audit_sha256"], require_complete=True,
                           verify_output=verify_output)
    complete = check_completion(
        read_json(worker_artifact(directory, "complete.json")),
        stage, condition, protocol_sha, audit, answers,
    )
    return complete, audit["runtime"]


def validate_stage(out, stage, *, rescore=False, conditions=None):
    protocol = load_protocol(out)
    verify_output = cpu_output_verifier(out) if rescore else None
    completions, runtime = {}, None
    selected = tuple(CONDITION_ORDER if conditions is None else conditions)
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(CONDITIONS):
        raise ValueError("Invalid conditions requested for validation")
    for condition in selected:
        complete, current = validate_condition(
            out / stage / condition, protocol, stage, condition, verify_output=verify_output,
        )
        if runtime is not None and runtime != current:
            raise ValueError(f"Runtime identity differs across {stage} conditions")
        runtime = current
        completions[condition] = complete
    return completions


def run_worker(out, stage, condition):
    directory = out / stage / condition
    durable_mkdir(directory.parent)
    durable_mkdir(directory)
    with locked(directory / ".worker.lock"):
        error_file = worker_artifact(directory, "error.json")
        try:
            return run_locked_worker(out, stage, condition, directory)
        except Exception as error:
            diagnostics = {"status": "error", "stage": stage, "condition": condition,
                           "error": str(error), "traceback": traceback.format_exc()}
            if hasattr(error, "record"):
                diagnostics["record"] = error.record
                diagnostics["protocol_sha256"] = error.record["protocol_sha256"]
            atomic_json(error_file, diagnostics, replace=True)
            raise


def run_locked_worker(out, stage, condition, directory):
    check_worker_directory(directory)
    protocol = load_protocol(out)
    protocol_sha = protocol["protocol_sha256"]
    cases = stage_cases(protocol["cases"], stage)
    completed_file = worker_artifact(directory, "complete.json")
    if completed_file.exists():
        complete, _ = validate_condition(directory, protocol, stage, condition,
                                         verify_output=cpu_output_verifier(out))
        return complete

    backend, tensor_hash, audit = start_backend(out, protocol, stage, condition)
    audit_path = worker_artifact(directory, "model_audit.json")
    if audit_path.exists():
        prior = check_audit(read_json(audit_path), protocol, stage, condition)
        if canonical(prior) != canonical(audit):
            raise ValueError("Worker runtime or measured audit differs from the resumed condition")
    else:
        atomic_json(audit_path, audit)
    audit_sha = audit["model_audit_sha256"]
    evaluator = official_evaluator()
    verify_output = output_verifier(
        evaluator, backend.tokenizer,
        eos_set(backend.model.generation_config.eos_token_id, backend.tokenizer),
    )
    Case = frozen_module("data").Case
    official_record = frozen_module("evaluation").record
    quality_flags = frozen_module("quality").quality_flags
    records_dir = directory / "records"
    durable_mkdir(records_dir)
    existing = scan_records(records_dir, cases, stage, condition, protocol_sha, audit_sha,
                            verify_output=verify_output)
    print(f"{stage}/{condition}: verified model audit {audit_sha}, resuming {len(existing)}/{len(cases)}",
          flush=True)

    try:
        for entry in cases:
            name = record_name(entry)
            if name in existing:
                continue
            case = Case.from_dict(entry["input"])
            encoded = backend._encode(case)
            model_input = {
                "rendered_prompt": backend._prompt_text(case),
                "input_token_ids": encoded.input_ids[0].tolist(),
                "attention_mask": encoded.attention_mask[0].tolist(),
            }
            if canonical(model_input) != canonical(entry["model_input"]):
                raise ValueError(f"Frozen input tokenization changed for {name}")
            print(f"{stage}/{condition}: generating {name}", flush=True)
            generation = backend.generate((case,))[0]
            row = official_record(case, generation, evaluator.score(case, generation.response))
            row["generation"]["token_ids"] = list(row["generation"]["token_ids"])
            row.update(
                stage=stage, condition=condition, split=entry["split"],
                protocol_sha256=protocol_sha, model_audit_sha256=audit_sha,
                model_input=model_input, response_lines=generation.response.splitlines(),
            )
            row["quality_indicators"] = quality_indicators(row, quality_flags(row))
            row["historical_reproduction"] = reproduction(row, entry, condition)
            row = seal(row, "record_sha256")
            try:
                validate_record(row, entry, stage, condition, protocol_sha, audit_sha, verify_output)
            except ValueError as error:
                error.record = row
                raise
            atomic_json(records_dir / name, row, staging_dir=directory)
    finally:
        try:
            final = {name: tensor_hash(param) for name, param in backend.model.named_parameters()}
            verify_parameter_hashes(final, audit["active_parameter_hashes"], "Post-generation")
            if ordered_parameter_fingerprint(list(final), final) != audit["active_parameter_fingerprint"]:
                raise ValueError("Post-generation parameter order changed")
        except Exception as error:
            atomic_json(directory / "model_audit_failure.json", {
                "error": str(error), "stage": stage, "condition": condition,
                "protocol_sha256": protocol_sha, "model_audit_sha256": audit_sha,
            })
            raise

    answers = scan_records(records_dir, cases, stage, condition, protocol_sha, audit_sha,
                           require_complete=True, verify_output=verify_output)
    complete = seal(completion_payload(stage, condition, protocol_sha, audit, answers),
                    "complete_sha256")
    worker_artifact(directory, "error.json").unlink(missing_ok=True)
    atomic_json(completed_file, complete)
    return complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name != "prepare":
            command.add_argument("--stage", choices=STAGES, required=True)
        if name == "run":
            command.add_argument("--condition", choices=CONDITIONS, required=True)
        elif name == "validate":
            command.add_argument("--condition", choices=CONDITIONS)
    args = parser.parse_args(argv)
    validate_run_path(args.out)
    if args.command == "prepare":
        protocol = prepare(args.out)
        print(canonical({"protocol_sha256": protocol["protocol_sha256"], "cases": len(protocol["cases"])}))
    elif args.command == "run":
        complete = run_worker(args.out, args.stage, args.condition)
        print(canonical({"condition": args.condition, "cases": complete["cases"],
                         "complete_sha256": complete["complete_sha256"]}))
    else:
        completions = validate_stage(args.out, args.stage, rescore=True,
                                     conditions=[args.condition] if args.condition else None)
        result = {name: value["cases"] for name, value in completions.items()}
        print(canonical({"stage": args.stage, "validated": result}))


if __name__ == "__main__":
    main()
