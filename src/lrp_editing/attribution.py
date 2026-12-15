import base64
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .config import AttributionConfig
from .data import Case
from .evaluation import Generation
from .io import file_hash


@dataclass(frozen=True)
class Attribution:
    case_id: str
    status: str
    reason: str = ""
    heatmap: str | None = None
    graph: dict | list | None = None
    graph_file: str | None = None
    graph_sha256: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class AttributionProvider(Protocol):
    def analyze(self, case: Case, generation: Generation) -> Attribution: ...


class SkippedAttribution:
    def analyze(self, case: Case, generation: Generation) -> Attribution:
        return Attribution(case.case_id, "skipped", "Attribution disabled by configuration")


class ArtifactAttribution:
    """Reads exported artifacts; it does not pretend to run Debug-XAI."""

    def __init__(self, directory: str):
        self.root = Path(directory).resolve()
        self.index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))

    def _path(self, relative: str, max_bytes: int) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("Artifact must be a file inside artifact_dir")
        if path.stat().st_size > max_bytes:
            raise ValueError(f"Artifact exceeds {max_bytes} bytes")
        return path

    def analyze(self, case: Case, generation: Generation) -> Attribution:
        entry = self.index.get(case.case_id)
        if entry is None:
            return Attribution(case.case_id, "missing", "No attribution supplied for this case")
        if entry.get("case_fingerprint") != case.fingerprint:
            raise ValueError(f"Attribution input fingerprint mismatch for case {case.case_id}")
        if entry.get("raw_response") != generation.raw_response:
            raise ValueError(f"Attribution response mismatch for case {case.case_id}")
        heatmap = None
        if entry.get("heatmap"):
            path = self._path(entry["heatmap"], 5 * 1024 * 1024)
            if not path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Attribution heatmap must be PNG")
            heatmap = str(path)
        graph = None
        graph_file = None
        graph_sha256 = None
        if entry.get("graph"):
            path = self._path(entry["graph"], 128 * 1024 * 1024)
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(parsed, (dict, list)):
                raise ValueError("Attribution graph must be a JSON object or array")
            graph_file = str(path)
            graph_sha256 = file_hash(path)
            if path.stat().st_size <= 100_000:
                graph = parsed
        if heatmap is None and graph_file is None:
            raise ValueError("An attribution entry must contain a heatmap or graph")
        return Attribution(
            case.case_id,
            "provided",
            heatmap=heatmap,
            graph=graph,
            graph_file=graph_file,
            graph_sha256=graph_sha256,
        )


def provider_from_config(config: AttributionConfig) -> AttributionProvider:
    if config.mode == "skip":
        return SkippedAttribution()
    return ArtifactAttribution(config.artifact_dir)


def image_data_url(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")
