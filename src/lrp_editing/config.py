import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/ifeval/input_data.jsonl"
    evaluator_root: str = "data/ifeval/official"
    nltk_data: str = "data/nltk"
    edit_case_ids: tuple[str, ...] | None = None
    holdout_case_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelConfig:
    name_or_path: str = "Qwen/Qwen3-0.6B"
    backend: str = "transformers"
    device: str = "cpu"
    dtype: str = "float32"
    cache_dir: str = "data/huggingface"
    local_files_only: bool = False
    vllm_python: str | None = None
    vllm_work_dir: str | None = None
    vllm_gpu_memory_utilization: float = 0.25
    vllm_max_model_len: int = 8192
    vllm_max_num_seqs: int = 32
    shared_lrp: bool = False


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 2048
    enable_thinking: bool = False
    seed: int = 0


@dataclass(frozen=True)
class EditorConfig:
    model: str = "gpt-6-astra"
    prompt_template: str = "mechanism_v1"
    context_probes: bool = False
    research_protocol: bool = False
    official_checker_only: bool = False
    numeric_python: str | None = str(Path(__file__).resolve().parents[2] / ".venv-cpu/bin/python")
    api: str = "chat_completions"
    api_key_env: str = "ASTRA_API_KEY"
    base_url_env: str = "ASTRA_BASE_URL"
    reasoning_effort: str | None = None
    max_output_tokens: int = 8192
    timeout_seconds: float = 180
    max_retries: int = 2
    max_rounds: int = 30
    max_tool_calls: int = 100
    max_forward_passes: int = 10
    max_cases_per_pass: int = 32
    max_failure_cases: int = 3


@dataclass(frozen=True)
class WeightConfig:
    max_read_elements: int = 4096
    max_edit_elements: int = 2_000_000
    edit_policy: str = "mit_exp8"
    allowed_layers: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.allowed_layers is None:
            return
        layers = self.allowed_layers
        if (
            not isinstance(layers, (list, tuple))
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("allowed_layers must be null or a list of unique nonnegative integers")
        object.__setattr__(self, "allowed_layers", tuple(sorted(layers)))


@dataclass(frozen=True)
class AttributionConfig:
    mode: str = "skip"
    artifact_dir: str | None = None
    include_images: bool = True


@dataclass(frozen=True)
class AcceptanceConfig:
    require_no_regressions: bool = True
    export_full_model: bool = False


@dataclass(frozen=True)
class Config:
    output_root: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    editor: EditorConfig = field(default_factory=EditorConfig)
    weights: WeightConfig = field(default_factory=WeightConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _construct(cls: type, values: dict) -> Any:
    if not isinstance(values, dict):
        raise ValueError(f"{cls.__name__} must be an object")
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    for item in fields(cls):
        if item.name not in values:
            continue
        value, default = values[item.name], item.default
        if item.name == "numeric_python" and value is None:
            continue
        if type(default) is bool and type(value) is not bool:
            raise ValueError(f"{item.name} must be a boolean")
        if type(default) is str and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{item.name} must be a nonempty string")
        if type(default) is int and type(value) is not int:
            raise ValueError(f"{item.name} must be an integer")
    if "timeout_seconds" in values:
        timeout = values["timeout_seconds"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout):
            raise ValueError("timeout_seconds must be finite")
    if values.get("numeric_python") is not None and (
        not isinstance(values["numeric_python"], str) or not values["numeric_python"].strip()
    ):
        raise ValueError("numeric_python must be a nonempty executable path")
    return cls(**values)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    _construct(Config, raw)

    def resolve(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Paths must be nonempty strings")
        return str((path.parent / Path(value).expanduser()).resolve())

    values = {}
    sections = {
        "data": DataConfig,
        "model": ModelConfig,
        "generation": GenerationConfig,
        "editor": EditorConfig,
        "weights": WeightConfig,
        "attribution": AttributionConfig,
        "acceptance": AcceptanceConfig,
    }
    path_fields = {
        "data": ("path", "evaluator_root", "nltk_data"),
        "model": ("cache_dir", "vllm_python", "vllm_work_dir"),
        "attribution": ("artifact_dir",),
        "editor": ("numeric_python",),
    }
    for section, cls in sections.items():
        section_values = asdict(_construct(cls, raw.get(section, {})))
        for key in path_fields.get(section, ()):
            if section_values[key] is not None:
                if key in ("numeric_python", "vllm_python"):
                    executable = path.parent / Path(section_values[key]).expanduser()
                    section_values[key] = str(executable.parent.resolve() / executable.name)
                else:
                    section_values[key] = resolve(section_values[key])
        if section == "model" and section_values["name_or_path"].startswith(("/", ".", "~")):
            section_values["name_or_path"] = resolve(section_values["name_or_path"])
        if section == "data":
            for key in ("edit_case_ids", "holdout_case_ids"):
                ids = section_values[key]
                if key == "holdout_case_ids" and ids is None:
                    raise ValueError("data.holdout_case_ids must be a list")
                if ids is not None:
                    if not isinstance(ids, (list, tuple)):
                        raise ValueError(f"data.{key} must be a list")
                    if any(type(i) not in (str, int) or not str(i) for i in ids):
                        raise ValueError(f"Invalid case ID in data.{key}")
                    section_values[key] = tuple(str(i) for i in ids)
                    if len(set(section_values[key])) != len(ids):
                        raise ValueError(f"Duplicate IDs in data.{key}")
        values[section] = cls(**section_values)
    config = Config(output_root=resolve(raw.get("output_root", "../runs")), **values)
    if config.model.backend not in ("transformers", "vllm"):
        raise ValueError("model.backend must be transformers or vllm")
    if config.model.shared_lrp and config.model.backend != "vllm":
        raise ValueError("shared_lrp requires the hybrid vllm backend")
    if config.model.backend == "vllm":
        if not config.model.vllm_python or not config.model.vllm_work_dir:
            raise ValueError("vllm requires vllm_python and vllm_work_dir")
        fraction = config.model.vllm_gpu_memory_utilization
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("vllm_gpu_memory_utilization must be between zero and one")
        if config.model.vllm_max_model_len < 1 or config.model.vllm_max_num_seqs < 1:
            raise ValueError("vllm context and sequence limits must be positive")
    if config.model.dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("model.dtype must be float32, float16 or bfloat16")
    if config.editor.api not in ("chat_completions", "responses"):
        raise ValueError("editor.api must be chat_completions or responses")
    if config.editor.prompt_template not in (
        "legacy",
        "mit_exp8_ifeval",
        "mit_exp8_evidence",
        "mechanism_v1",
    ):
        raise ValueError("Unknown editor.prompt_template")
    if config.editor.prompt_template == "mechanism_v1" and not config.editor.numeric_python:
        raise ValueError("mechanism_v1 requires numeric_python for computed weight updates")
    if config.editor.context_probes and config.editor.prompt_template not in (
        "mit_exp8_evidence",
        "mechanism_v1",
    ):
        raise ValueError("context_probes requires mit_exp8_evidence or mechanism_v1")
    if config.editor.research_protocol and (
        not config.editor.numeric_python
        or config.editor.prompt_template not in ("mit_exp8_evidence", "mechanism_v1")
    ):
        raise ValueError("research_protocol requires numeric_python and an evidence-aware prompt")
    if config.weights.edit_policy not in ("unrestricted", "mit_exp8"):
        raise ValueError("Unknown weights.edit_policy")
    if (
        config.editor.prompt_template in ("mit_exp8_ifeval", "mit_exp8_evidence", "mechanism_v1")
        and config.weights.edit_policy != "mit_exp8"
    ):
        raise ValueError(
            f"{config.editor.prompt_template} prompt requires weights.edit_policy=mit_exp8"
        )
    if config.attribution.mode not in ("skip", "artifacts"):
        raise ValueError("attribution.mode must be skip or artifacts")
    if config.attribution.mode == "artifacts" and not config.attribution.artifact_dir:
        raise ValueError("attribution.artifact_dir is required in artifacts mode")
    for section in (config.generation, config.editor, config.weights):
        for key, value in asdict(section).items():
            if key.startswith("max_") and key != "max_retries":
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
    if config.editor.timeout_seconds <= 0 or config.editor.max_retries < 0:
        raise ValueError("Invalid editor timeout or retry count")
    if not 0 <= config.generation.seed < 2**64:
        raise ValueError("generation.seed must be in [0, 2**64)")
    overlap = set(config.data.edit_case_ids or ()) & set(config.data.holdout_case_ids)
    if overlap:
        raise ValueError(f"Edit and holdout IDs overlap: {sorted(overlap)}")
    return config
