#!/usr/bin/env python3
"""Prepare a fresh base-model experiment; never starts training.

Uses all 379 ordered TRAIN cases and the fixed 162 TEST cases, with no DEV.
This is not the historical seed45d47/prefix5 replay. No 900-second supervisor
is installed by this script: the canonical shared internal budget is 7200s.
External read-only model/interpreter inputs require explicit validation-only
mode; actual LRP runs require repo-local inputs. Generated files and caches
remain under this checkout's runs/ or temp/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys

from prepare_assets import ROOT, cache_environment, inside, load_lock, sha256, validate_assets

sys.dont_write_bytecode = True


def load_protocol(root: Path = ROOT) -> dict:
    value = json.loads((root / "experiments/protocols/ifeval_379_162.json").read_text())
    splits = value["fixed_splits"]
    if (set(splits) != {"train", "development", "test"}
            or len(splits["train"]) != 379 or splits["development"]
            or len(splits["test"]) != 162
            or value["training_order"] != splits["train"]):
        raise ValueError("Invalid fixed 379/0/162 protocol or training order")
    ids = splits["train"] + splits["test"]
    if len(set(ids)) != 541 or any(type(case_id) is not str for case_id in ids):
        raise ValueError("Protocol IDs must be unique strings with disjoint splits")
    return value


def history_window(raw: str) -> int | None:
    if raw == "full":
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise argparse.ArgumentTypeError("Use full or a positive recent-history window size")
    return int(raw)


def interpreter(root: Path, raw: str) -> Path:
    requested = root / raw
    # Preserve the virtualenv executable symlink, while resolving its parent.
    path = requested.parent.resolve() / requested.name
    if not path.is_file():
        raise ValueError(f"Interpreter must exist: {raw}")
    return path


def input_scope(root: Path, inputs: dict[str, Path], *, allow_external: bool) -> dict:
    external = {name: str(path) for name, path in inputs.items()
                if not path.is_relative_to(root.resolve())}
    if external and not allow_external:
        names = ", ".join(external)
        raise ValueError(f"External inputs ({names}) require --allow-external-inputs-for-validation. "
                         "This mode permits prepare/check only; full LRP runs need repo-local inputs.")
    return external


def relative(path: Path, folder: Path) -> str:
    value = Path(os.path.relpath(path, folder)).as_posix()
    return value if value.startswith(".") else "./" + value


def build_configs(root: Path, directory: Path, assets: Path, model: Path,
                  numeric: Path, vllm: Path, protocol: dict, *, window: int | None,
                  epochs: int, editor_model: str) -> tuple[dict, dict]:
    def rel(path):
        return relative(path, directory)
    train = protocol["training_order"]
    editing = {
        "output_root": "./results",
        "data": {"path": rel(assets / "ifeval/input_data.jsonl"),
                 "evaluator_root": rel(assets / "ifeval/official"),
                 "nltk_data": rel(assets / "nltk"), "edit_case_ids": train,
                 "holdout_case_ids": []},
        "model": {"name_or_path": rel(model), "backend": "vllm", "device": "cuda:0",
                  "dtype": "float32", "local_files_only": True, "shared_lrp": True,
                  "cache_dir": "./temp/huggingface", "vllm_python": rel(vllm),
                  "vllm_work_dir": "./runtime/vllm", "vllm_gpu_memory_utilization": 0.25,
                  "vllm_max_model_len": 8192, "vllm_max_num_seqs": 32},
        "generation": {"max_new_tokens": 2048, "enable_thinking": False, "seed": 0},
        "editor": {"model": editor_model, "prompt_template": "mechanism_v1",
                   "numeric_python": rel(numeric), "context_probes": True,
                   "research_protocol": True, "official_checker_only": True,
                   "api": "chat_completions", "api_key_env": "ASTRA_API_KEY",
                   "base_url_env": "ASTRA_BASE_URL", "reasoning_effort": "xhigh",
                   "max_output_tokens": 16384, "timeout_seconds": 180, "max_retries": 2,
                   "max_rounds": 200, "max_tool_calls": 300, "max_forward_passes": 50,
                   "max_cases_per_pass": 1, "max_failure_cases": 1},
        "weights": {"allowed_layers": [12, 13, 14], "edit_policy": "mit_exp8",
                    "max_read_elements": 4096, "max_edit_elements": 2000000},
        "attribution": {"mode": "skip", "artifact_dir": None, "include_images": False},
        "acceptance": {"require_no_regressions": True, "export_full_model": False},
    }
    evolution = {
        "schema": "lrp-autosaddler/v1", "editing_config": "./editing.json",
        "autosaddler_root": rel(root / "external/AutoSaddler"),
        "manifest_path": "./manifest.json", "run_root": "./results", "artifact_root": None,
        "epochs": epochs, "batch_size": 1, "seed": 42, "session_timeout_seconds": 7200,
        "session_retries": 0, "threads": 4, "development_size": 0,
        "editor_transport": "copilot", "fixed_splits": protocol["fixed_splits"],
        "training_batches": [[case_id] for case_id in train], "training_batch_offset": 0,
        "require_development_improvement": False, "require_training_protection": True,
        "history_only_acceptance": True, "training_protection_max_failures": 1,
        "protect_skipped_cases": True, "parent_selection_mode": "event_triggered",
        "parent_selection_failure_threshold": 5, "repair_max_weight_writes": None,
        "initial_protected_case_ids": [], "initial_protection_evaluation_id": None,
        "online_attribution": {"device": "cuda:0", "max_tokens": 4096, "chunk_size": 16,
            "timeout_seconds": 3600, "vote_provider": "copilot_sdk", "all_cases": True,
            "fresh_edited_objectives": True, "prebuild_transition_layers": [12, 13, 14]},
    }
    if window is not None:
        evolution.update(training_protection_window_size=window, initial_protected_case_order=[])
    return editing, evolution


def environment_text(name: str) -> str:
    return f'''# Source this file before prepare/check/run; it does not start a process.
REPO_ROOT="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")/../.." && pwd)"
RUN_DIR="$REPO_ROOT/runs/{name}"
export LRP_PROJECT_ROOT="$REPO_ROOT"
export LRP_NUMERIC_SANDBOX="${{LRP_NUMERIC_SANDBOX:-landlock}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$REPO_ROOT/external/AutoSaddler/src${{PYTHONPATH:+:$PYTHONPATH}}"
export TMPDIR="$RUN_DIR/temp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$RUN_DIR/temp/xdg"
export HF_HOME="$RUN_DIR/temp/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TORCH_HOME="$RUN_DIR/temp/torch"
export CUDA_CACHE_PATH="$RUN_DIR/temp/cuda"
export TRITON_CACHE_DIR="$RUN_DIR/temp/triton"
export VLLM_CACHE_ROOT="$RUN_DIR/temp/vllm"
export VLLM_CONFIG_ROOT="$RUN_DIR/runtime/vllm_config"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HUB_CACHE" "$HF_XET_CACHE" \\
  "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT"
'''


def write_new_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="New directory name under runs/")
    parser.add_argument("--history-window", type=history_window, default=None, metavar="full|N")
    parser.add_argument("--assets-dir", default="temp/assets")
    parser.add_argument("--model-dir", help="Existing pinned model input; external paths require validation-only mode")
    parser.add_argument("--numeric-python", default=".venv-cpu/bin/python",
                        help="Existing numeric interpreter input; defaults to the repo-local CPU environment")
    parser.add_argument("--vllm-python", default=".venv-infer/bin/python",
                        help="Existing vLLM interpreter input; defaults to the repo-local inference environment")
    parser.add_argument("--allow-external-inputs-for-validation", action="store_true",
                        help="Permit external read-only inputs for prepare/check only; omit training commands")
    parser.add_argument("--editor-model", default="gpt-6-astra")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--prepare-manifest", action="store_true",
                        help="Also run canonical manifest preparation; no generation or training")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name) or args.epochs < 1:
        raise ValueError("Use a safe fresh run name and positive epochs")
    directory = inside(ROOT, f"runs/{args.name}", under="runs")
    if directory.exists():
        raise ValueError("Run directory already exists; choose a fresh name, never overwrite a run")
    assets = inside(ROOT, args.assets_dir, under="temp")
    model = ((ROOT / args.model_dir).resolve() if args.model_dir
             else inside(ROOT, assets / "models/Qwen3-1.7B"))
    numeric = interpreter(ROOT, args.numeric_python)
    vllm = interpreter(ROOT, args.vllm_python)
    main_python = interpreter(ROOT, sys.executable)
    external_inputs = input_scope(ROOT, {"model_dir": model, "main_python": main_python,
        "numeric_python": numeric, "vllm_python": vllm},
        allow_external=args.allow_external_inputs_for_validation)
    protocol = load_protocol()
    lock = load_lock()
    validation = validate_assets(assets, lock, model_dir=model)
    if protocol["dataset_sha256"] != validation["dataset_sha256"]:
        raise ValueError("Split protocol and downloaded input hashes differ")
    cache_environment(ROOT, create=True)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from lrp_editing.evolution.settings import load_settings, prepare

    editing, evolution = build_configs(ROOT, directory, assets, model, numeric, vllm, protocol,
        window=args.history_window, epochs=args.epochs, editor_model=args.editor_model)
    directory.mkdir(parents=True, exist_ok=False)
    write_new_json(directory / "editing.json", editing)
    write_new_json(directory / "evolution.json", evolution)
    (directory / "run_env.sh").write_text(environment_text(args.name), encoding="utf-8")
    try:
        settings = load_settings(directory / "evolution.json")
        if (settings.iterations != 379 * args.epochs or settings.training_batch_offset != 0
                or settings.initial_protected_case_ids or settings.initial_protection_evaluation_id):
            raise ValueError("Fresh run accidentally inherited historical prefix or protection state")
        if args.prepare_manifest:
            prepare(settings)
    except Exception as error:
        write_new_json(directory / "preparation_failed.json", {"error": str(error),
            "training_started": False, "action": "Inspect and choose a new run name after correcting inputs."})
        raise
    result = {
        "schema": "mech-wsp-fresh-run/v1", "run_directory": str(directory),
        "canonical_settings_validated": True, "manifest_prepared": args.prepare_manifest,
        "validation_only": args.allow_external_inputs_for_validation,
        "external_read_only_inputs": external_inputs,
        "counts": {"train": 379, "development": 0, "test": 162},
        "iterations": settings.iterations, "history_window": args.history_window,
        "initial_checkpoint": "Original Qwen/Qwen3-1.7B public base; all seven files hash-verified",
        "initial_protection_pool": [], "training_batch_offset": 0,
        "historical_seed45d47_replay": False, "historical_prefix5_imported": False,
        "editing_wall_900_seconds_enforced": False,
        "budget_note": "Canonical shared7200s internal budget remains; install a separately reviewed external900s supervisor if required.",
        "settings_sha256": sha256(directory / "evolution.json"),
        "training_started": False,
    }
    write_new_json(directory / "fresh_protocol.json", result)
    command = shlex.join([str(main_python), "-m", "lrp_editing.cli", "evolution"])
    config = shlex.quote(f"runs/{args.name}/evolution.json")
    commands = {"environment": f"source runs/{args.name}/run_env.sh",
                "prepare": f"{command} prepare --config {config}",
                "check": f"{command} check --config {config}"}
    if args.allow_external_inputs_for_validation:
        commands["note"] = ("Validation only: no training command is provided. Full LRP runtime "
                            "requires model and interpreter inputs inside this checkout.")
    else:
        commands["run"] = f"{command} run --config {config} --run-id epoch1"
    write_new_json(directory / "commands.json", commands)
    print(json.dumps({**result, "commands": commands}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise SystemExit(f"prepare_run: {error}") from error
