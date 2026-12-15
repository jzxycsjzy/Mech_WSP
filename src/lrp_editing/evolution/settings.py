import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from ..config import Config, load_config
from ..data import Dataset
from ..io import file_hash


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=4, allow_nan=False) + "\n"


def write_json4(path, value, *, durable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json_text(value))
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    temporary.replace(path)
    if durable and os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


@dataclass(frozen=True)
class EvolutionSettings:
    config_path: Path
    editing: Config
    autosaddler_root: Path
    manifest_path: Path
    run_root: Path
    artifact_root: Path | None
    epochs: int
    batch_size: int
    seed: int
    session_timeout_seconds: int
    session_retries: int
    threads: int
    development_size: int = 50
    editor_transport: str = "openai"
    milestone_epochs: tuple[int, ...] = ()
    online_attribution: dict | None = None
    fixed_splits: dict | None = None
    training_batches: tuple[tuple[str, ...], ...] | None = None
    training_batch_offset: int = 0
    require_development_improvement: bool = False
    require_training_protection: bool = False
    repair_max_weight_writes: int | None = None
    development_max_prompt_regression: int | None = None
    initial_protected_case_ids: tuple[str, ...] = ()
    initial_protected_case_order: tuple[str, ...] = ()
    initial_protection_evaluation_id: str | None = None
    parent_selection_mode: str = "every_case"
    parent_selection_failure_threshold: int = 5
    history_only_acceptance: bool = False
    training_protection_max_failures: int = 0
    protect_skipped_cases: bool = False
    training_protection_window_size: int | None = None

    @property
    def batches_per_epoch(self):
        if self.training_batches is not None:
            return len(self.training_batches)
        return len(self.editing.data.edit_case_ids) // self.batch_size

    @property
    def iterations(self):
        total = self.epochs * self.batches_per_epoch
        if (
            type(self.training_batch_offset) is not int
            or not 0 <= self.training_batch_offset < total
        ):
            raise ValueError("training_batch_offset must leave at least one planned iteration")
        if self.training_batch_offset and self.training_batches is None:
            raise ValueError("training_batch_offset requires an explicit full training batch plan")
        return total - self.training_batch_offset

    def resolved(self):
        value = {
            "schema": "lrp-autosaddler/v1",
            "editing": self.editing.to_dict(),
            "autosaddler_root": str(self.autosaddler_root),
            "manifest_path": str(self.manifest_path),
            "run_root": str(self.run_root),
            "artifact_root": str(self.artifact_root) if self.artifact_root else None,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "session_timeout_seconds": self.session_timeout_seconds,
            "session_retries": self.session_retries,
            "threads": self.threads,
            "development_size": self.development_size,
            "editor_transport": self.editor_transport,
        }
        if self.milestone_epochs:
            value["milestone_epochs"] = list(self.milestone_epochs)
        if self.online_attribution is not None:
            value["online_attribution"] = self.online_attribution
        if self.fixed_splits is not None:
            value["fixed_splits"] = self.fixed_splits
        if self.training_batches is not None:
            value["training_batches"] = [list(batch) for batch in self.training_batches]
        if self.training_batch_offset:
            value["training_batch_offset"] = self.training_batch_offset
        if self.history_only_acceptance:
            value.update(history_only_acceptance=True,
                training_protection_max_failures=self.training_protection_max_failures,
                protect_skipped_cases=self.protect_skipped_cases)
        if self.require_development_improvement:
            value["require_development_improvement"] = True
        if self.require_training_protection:
            value["require_training_protection"] = True
        if self.repair_max_weight_writes is not None:
            value["repair_max_weight_writes"] = self.repair_max_weight_writes
        if self.development_max_prompt_regression is not None:
            value["development_max_prompt_regression"] = self.development_max_prompt_regression
        if self.training_protection_window_size is not None:
            value["training_protection_window_size"] = self.training_protection_window_size
            value["initial_protected_case_order"] = list(self.initial_protected_case_order)
        if self.initial_protected_case_ids:
            value["initial_protected_case_ids"] = list(self.initial_protected_case_ids)
            value["initial_protection_evaluation_id"] = self.initial_protection_evaluation_id
        if self.parent_selection_mode != "every_case":
            value["parent_selection_mode"] = self.parent_selection_mode
        if self.parent_selection_mode != "every_case" or self.parent_selection_failure_threshold != 5:
            value["parent_selection_failure_threshold"] = self.parent_selection_failure_threshold
        return json.loads(json_text(value))


def load_settings(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    required = {
        "schema",
        "editing_config",
        "autosaddler_root",
        "manifest_path",
        "run_root",
        "artifact_root",
        "epochs",
        "batch_size",
        "seed",
        "session_timeout_seconds",
        "session_retries",
        "threads",
        "development_size",
        "editor_transport",
    }
    optional = {
        "milestone_epochs",
        "online_attribution",
        "fixed_splits",
        "training_batches",
        "training_batch_offset",
        "require_development_improvement",
        "require_training_protection",
        "repair_max_weight_writes",
        "development_max_prompt_regression",
        "initial_protected_case_ids",
        "initial_protected_case_order",
        "training_protection_window_size",
        "initial_protection_evaluation_id",
        "parent_selection_mode",
        "parent_selection_failure_threshold",
        "history_only_acceptance",
        "training_protection_max_failures",
        "protect_skipped_cases",
    }
    if not isinstance(value, dict) or set(value) - optional != required:
        raise ValueError(
            f"Evolution config requires exactly {sorted(required)}; optional: {sorted(optional)}"
        )
    if value["schema"] != "lrp-autosaddler/v1":
        raise ValueError("Unsupported evolution schema")
    require_development_improvement = value.get("require_development_improvement", False)
    if type(require_development_improvement) is not bool:
        raise ValueError("require_development_improvement must be a boolean")
    initial_order = value.get("initial_protected_case_order", [])
    if not isinstance(initial_order, list):
        raise ValueError("initial_protected_case_order must be a list")
    initial_protected = value.get("initial_protected_case_ids", [])
    if not isinstance(initial_protected, list):
        raise ValueError("initial_protected_case_ids must be a list of TRAIN IDs")
    offset = value.get("training_batch_offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("training_batch_offset must be a nonnegative integer")
    for key in ("epochs", "batch_size", "session_timeout_seconds", "threads"):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "session_retries"):
        if type(value[key]) is not int or value[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    milestones = value.get("milestone_epochs", [])
    if (
        not isinstance(milestones, list)
        or any(type(epoch) is not int or not 1 <= epoch <= value["epochs"] for epoch in milestones)
        or milestones != sorted(set(milestones))
    ):
        raise ValueError("milestone_epochs must be unique increasing epochs within the budget")
    if value["editor_transport"] not in ("openai", "copilot"):
        raise ValueError("editor_transport must be openai or copilot")

    def resolve(key):
        raw = value[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{key} must be a path")
        return (path.parent / Path(raw).expanduser()).resolve()

    editing = load_config(resolve("editing_config"))
    if not editing.data.edit_case_ids:
        raise ValueError("Editing config must name nonempty data.edit_case_ids")
    if editing.data.holdout_case_ids:
        raise ValueError("Evolution owns held-out splits; leave data.holdout_case_ids empty")
    dataset = Dataset.load(editing.data.path)
    if "training_batches" not in value and len(editing.data.edit_case_ids) % value["batch_size"]:
        raise ValueError("Use a batch_size dividing the configured training case count")
    split_dataset(
        dataset,
        editing.data.edit_case_ids,
        value["seed"],
        value["development_size"],
        fixed_splits=value.get("fixed_splits"),
        allow_empty_development=value.get("history_only_acceptance", False) is True,
    )
    batches = None
    if "training_batches" in value:
        batches = validate_training_batches(
            dataset, editing.data.edit_case_ids, value["training_batches"], value["batch_size"]
        )
    if editing.attribution.mode != "skip":
        raise ValueError("Evolution owns attribution routing; set editing.attribution.mode=skip")
    if editing.editor.max_cases_per_pass != value["batch_size"]:
        raise ValueError("max_cases_per_pass must equal batch_size")
    if not editing.model.local_files_only or not Path(editing.model.name_or_path).is_dir():
        raise ValueError("Evolution requires a local, immutable model directory")
    if editing.acceptance.export_full_model:
        raise ValueError("Evolution exports a delta checkpoint, not a full base-model copy")
    online = value.get("online_attribution")
    if online is not None:
        from .online import validate_online

        online = validate_online(online)
        if value["artifact_root"] is not None:
            raise ValueError("Online attribution cannot mix historical attribution caches")
        if editing.model.dtype != "float32" or editing.generation.enable_thinking:
            raise ValueError("Current-parent protocol requires float32, thinking disabled")
    run_root = resolve("run_root")
    model_root = Path(editing.model.name_or_path).resolve()
    if run_root.is_relative_to(model_root) or model_root.is_relative_to(run_root):
        raise ValueError("Run storage must be separate from source model weights")
    settings = EvolutionSettings(
        config_path=path,
        editing=editing,
        autosaddler_root=resolve("autosaddler_root"),
        manifest_path=resolve("manifest_path"),
        run_root=run_root,
        artifact_root=resolve("artifact_root") if value["artifact_root"] is not None else None,
        milestone_epochs=tuple(milestones),
        online_attribution=online,
        fixed_splits=value.get("fixed_splits"),
        training_batches=batches,
        training_batch_offset=offset,
        require_development_improvement=require_development_improvement,
        history_only_acceptance=value.get("history_only_acceptance", False),
        training_protection_max_failures=value.get("training_protection_max_failures", 0),
        protect_skipped_cases=value.get("protect_skipped_cases", False),
        require_training_protection=value.get("require_training_protection", False),
        repair_max_weight_writes=value.get("repair_max_weight_writes"),
        development_max_prompt_regression=value.get("development_max_prompt_regression"),
        initial_protected_case_ids=tuple(initial_protected),
        initial_protected_case_order=tuple(initial_order),
        training_protection_window_size=value.get("training_protection_window_size"),
        initial_protection_evaluation_id=value.get("initial_protection_evaluation_id"),
        parent_selection_mode=value.get("parent_selection_mode", "every_case"),
        parent_selection_failure_threshold=value.get("parent_selection_failure_threshold", 5),
        **{
            key: value[key]
            for key in (
                "epochs",
                "batch_size",
                "seed",
                "session_timeout_seconds",
                "session_retries",
                "threads",
                "development_size",
                "editor_transport",
            )
        },
    )
    _ = settings.iterations  # Validate continuation bounds against the complete frozen plan.
    validate_repair_settings(settings)
    return settings


def validate_repair_settings(settings):
    history = getattr(settings, "history_only_acceptance", False)
    failures = getattr(settings, "training_protection_max_failures", 0)
    skips = getattr(settings, "protect_skipped_cases", False)
    if type(history) is not bool or type(skips) is not bool:
        raise ValueError("history_only_acceptance and protect_skipped_cases must be booleans")
    if type(failures) is not int or failures < 0:
        raise ValueError("training_protection_max_failures must be a nonnegative integer")
    if history and (not getattr(settings, "require_training_protection", False)
                    or settings.require_development_improvement):
        raise ValueError("History-only acceptance requires training protection and no DEV gate")
    if not history and (failures or skips):
        raise ValueError("History failure allowance and skipped protection require history-only acceptance")
    mode = getattr(settings, "parent_selection_mode", "every_case")
    threshold = getattr(settings, "parent_selection_failure_threshold", 5)
    if mode not in ("every_case", "event_triggered", "incumbent_only"):
        raise ValueError("parent_selection_mode must be every_case, event_triggered or incumbent_only")
    if type(threshold) is not int or threshold < 1:
        raise ValueError("parent_selection_failure_threshold must be a positive integer")
    if mode != "every_case" and not (settings.require_development_improvement or history):
        raise ValueError("Incumbent parent selection requires full DEV acceptance")
    enabled = getattr(settings, "require_training_protection", False)
    cap = getattr(settings, "repair_max_weight_writes", None)
    regression = getattr(settings, "development_max_prompt_regression", None)
    if regression is not None:
        if type(regression) is not int or regression < 0:
            raise ValueError("development_max_prompt_regression must be null or a nonnegative integer")
        if not settings.require_development_improvement:
            raise ValueError("development_max_prompt_regression requires full DEV acceptance")
    initial = getattr(settings, "initial_protected_case_ids", ())
    identity = getattr(settings, "initial_protection_evaluation_id", None)
    if (not isinstance(initial, tuple) or any(not isinstance(case_id, str) or not case_id for case_id in initial)
            or tuple(sorted(set(initial))) != initial
            or (initial and not set(initial) <= set(settings.editing.data.edit_case_ids))):
        raise ValueError("initial_protected_case_ids must be unique sorted TRAIN IDs")
    window = getattr(settings, "training_protection_window_size", None)
    order = getattr(settings, "initial_protected_case_order", ())
    if window is not None and (type(window) is not int or window < 1 or not history):
        raise ValueError("training_protection_window_size requires history-only acceptance and a positive integer")
    if (not isinstance(order, tuple) or any(not isinstance(x, str) or not x for x in order)
            or len(set(order)) != len(order) or (window is None and order)
            or (window is not None and set(order) != set(initial))):
        raise ValueError("initial_protected_case_order must match the pinned pool and requires a window")
    if bool(initial) != (identity is not None) or (initial and (
            not enabled or not isinstance(identity, str) or not identity)):
        raise ValueError("initial_protection requires training protection, TRAIN IDs and a pinned evaluation identity")
    if type(enabled) is not bool:
        raise ValueError("require_training_protection must be a boolean")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("repair_max_weight_writes must be null or a positive integer")
    if cap is not None and not enabled:
        raise ValueError("repair_max_weight_writes requires training protection")
    if enabled and (
        settings.batch_size != 1
        or settings.editing.editor.max_cases_per_pass != 1
        or not (settings.require_development_improvement or history)
    ):
        raise ValueError("Training protection requires batch_size=1 and the full DEV gate")


def split_dataset(dataset, train_ids, seed, development_size=50, *, fixed_splits=None,
                  allow_empty_development=False):
    if not train_ids:
        raise ValueError("Training case IDs must be nonempty")
    train_ids = tuple(case.case_id for case in dataset.select(train_ids))
    if fixed_splits is not None:
        split_names = {"train", "development", "test"}
        if not isinstance(fixed_splits, dict) or set(fixed_splits) != split_names:
            raise ValueError("fixed_splits requires train, development and test")
        for split, ids in fixed_splits.items():
            if (not isinstance(ids, list) or (not ids and not (split == "development" and allow_empty_development))
                    or any(type(key) is not str for key in ids)):
                raise ValueError("Explicit split IDs must be nonempty lists of strings")
            if ids:
                dataset.select(ids)
        flattened = [key for ids in fixed_splits.values() for key in ids]
        if len(set(flattened)) != len(flattened):
            raise ValueError("Explicit splits overlap or duplicate cases")
        if set(flattened) != {case.case_id for case in dataset.cases}:
            raise ValueError("Explicit splits must cover the complete dataset")
        if tuple(fixed_splits["train"]) != train_ids:
            raise ValueError("Explicit train split must match configured training IDs in order")
        if type(development_size) is not int or development_size != len(
            fixed_splits["development"]
        ):
            raise ValueError("Explicit development split differs from development_size")
        if allow_empty_development and development_size != 0:
            raise ValueError("History-only acceptance requires an empty DEV split")
        return {key: list(ids) for key, ids in fixed_splits.items()}
    remaining = sorted(set(case.case_id for case in dataset.cases) - set(train_ids))
    random.Random(seed).shuffle(remaining)
    if allow_empty_development:
        if development_size != 0 or not remaining:
            raise ValueError("History-only acceptance requires empty DEV and nonempty TEST")
        return {"train": list(train_ids), "development": [], "test": remaining}
    if type(development_size) is not int or not 1 <= development_size < len(remaining):
        raise ValueError("development_size must leave nonempty development and test sets")
    return {
        "train": list(train_ids),
        "development": remaining[:development_size],
        "test": remaining[development_size:],
    }


def validate_training_batches(dataset, train_ids, batches, batch_size):
    if not isinstance(batches, list) or not batches:
        raise ValueError("training_batches must be a nonempty list")
    for batch in batches:
        if (
            not isinstance(batch, list)
            or not 1 <= len(batch) <= batch_size
            or any(type(key) is not str for key in batch)
        ):
            raise ValueError("Training batches must contain 1..batch_size string IDs")
        cases = dataset.select(batch)
        if len({case.to_dict()["instruction_id_list"][0] for case in cases}) != 1:
            raise ValueError("Each training batch must share one primary constraint")
    flattened = [key for batch in batches for key in batch]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(train_ids):
        raise ValueError("Training batches must cover every training case exactly once")
    return tuple(tuple(batch) for batch in batches)


def source_files(root):
    paths = [root / "src/autosaddler/__init__.py", root / "src/autosaddler/v2/__init__.py"]
    for part in ("core", "storage", "prompting", "harness", "providers"):
        paths.extend(sorted((root / "src/autosaddler/v2" / part).glob("*.py")))
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("AutoSaddler V2 source checkout is incomplete")
    if not (root / "src/autosaddler/v2/core/engine.py").is_file():
        raise ValueError("AutoSaddler V2 engine is missing")
    return paths


def prepared_manifest(settings):
    validate_repair_settings(settings)
    dataset = Dataset.load(settings.editing.data.path)
    splits = split_dataset(
        dataset,
        settings.editing.data.edit_case_ids,
        settings.seed,
        settings.development_size,
        fixed_splits=settings.fixed_splits,
        allow_empty_development=settings.history_only_acceptance,
    )
    if settings.training_batches is not None:
        validate_training_batches(
            dataset,
            settings.editing.data.edit_case_ids,
            [list(batch) for batch in settings.training_batches],
            settings.batch_size,
        )
    model = Path(settings.editing.model.name_or_path)
    assets = sorted(model.glob("*.safetensors")) + [
        model / "config.json",
        model / "tokenizer.json",
        model / "tokenizer_config.json",
        model / "generation_config.json",
    ]
    if not any(path.suffix == ".safetensors" for path in assets):
        raise ValueError("Local model safetensors are missing")
    if (model / "model.safetensors.index.json").exists():
        assets.append(model / "model.safetensors.index.json")
    assets.extend(source_files(settings.autosaddler_root))
    if settings.online_attribution is not None:
        from .online import implementation_assets

        assets.extend(implementation_assets(settings.online_attribution))
    evaluator = Path(settings.editing.data.evaluator_root)
    assets.append(evaluator / "provenance.json")
    provenance = json.loads((evaluator / "provenance.json").read_text())
    for relative, expected in provenance["files"].items():
        path = (evaluator / relative).resolve()
        if not path.is_relative_to(evaluator) or file_hash(path) != expected:
            raise ValueError("Official evaluator provenance mismatch")
        assets.append(path)
    nltk_english = Path(settings.editing.data.nltk_data) / "tokenizers/punkt_tab/english"
    assets.extend(
        nltk_english / name
        for name in (
            "abbrev_types.txt",
            "collocations.tab",
            "ortho_context.tab",
            "sent_starters.txt",
        )
    )
    if settings.artifact_root:
        if not settings.artifact_root.is_dir():
            raise ValueError("Configured attribution cache directory is missing")
        for case_id in splits["train"]:
            index = settings.artifact_root / case_id / "index.json"
            if not index.exists():
                continue
            entries = json.loads(index.read_text())
            if set(entries) != {case_id}:
                raise ValueError("Per-case attribution index must contain only its training case")
            assets.append(index)
            for key in ("graph", "heatmap"):
                if entries[case_id].get(key):
                    artifact = (index.parent / entries[case_id][key]).resolve()
                    if not artifact.is_relative_to(index.parent):
                        raise ValueError("Attribution artifact escapes its case directory")
                    assets.append(artifact)
    result = {
        "schema": "lrp-autosaddler-splits/v1",
        "dataset_path": str(dataset.source),
        "dataset_sha256": dataset.fingerprint,
        "settings": settings.resolved(),
        "splits": splits,
        "counts": {key: len(ids) for key, ids in splits.items()},
        "iterations": settings.iterations,
        "source_hashes": {str(path): file_hash(path) for path in assets},
        "execution": "prepared_only; no model loaded, generation, attribution or editor call",
    }
    if settings.editing.editor.research_protocol:
        from ..numeric import numeric_runtime

        result["numeric_runtime"] = numeric_runtime(settings.editing.editor.numeric_python)
    return result


def prepare(settings):
    manifest = prepared_manifest(settings)
    if settings.manifest_path.exists():
        if json.loads(settings.manifest_path.read_text()) != manifest:
            raise ValueError("Prepared inputs changed; choose a new manifest path")
    else:
        write_json4(settings.manifest_path, manifest)
    return manifest


def validate_prepared(settings):
    manifest = json.loads(settings.manifest_path.read_text())
    if manifest != prepared_manifest(settings):
        raise ValueError("Prepared settings, splits or immutable sources changed")
    return manifest
