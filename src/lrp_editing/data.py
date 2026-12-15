import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .io import canonical_json, file_hash


@dataclass(frozen=True)
class Case:
    case_id: str
    _json: str

    @classmethod
    def from_dict(cls, value: dict) -> "Case":
        required = {"key", "prompt", "instruction_id_list", "kwargs"}
        if not required <= value.keys():
            raise ValueError(f"IFEval case missing fields: {sorted(required - value.keys())}")
        if type(value["key"]) not in (str, int) or not str(value["key"]):
            raise ValueError("Case key must be a nonempty string or integer")
        if not isinstance(value["prompt"], str) or not value["prompt"].strip():
            raise ValueError("Case prompt must be nonempty")
        ids, kwargs = value["instruction_id_list"], value["kwargs"]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise ValueError("instruction_id_list must be a nonempty list of strings")
        if not isinstance(kwargs, list) or len(ids) != len(kwargs):
            raise ValueError("Each instruction must have exactly one kwargs object")
        if not all(isinstance(k, dict) for k in kwargs):
            raise ValueError("Instruction kwargs must be objects")
        return cls(str(value["key"]), canonical_json(value))

    def to_dict(self) -> dict:
        return json.loads(self._json)

    @property
    def prompt(self) -> str:
        return self.to_dict()["prompt"]

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self._json.encode()).hexdigest()


@dataclass(frozen=True)
class Dataset:
    cases: tuple[Case, ...]
    source: Path
    fingerprint: str

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        path = Path(path).resolve()
        before = file_hash(path)
        cases = []
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    cases.append(Case.from_dict(json.loads(line)))
                except (ValueError, TypeError, AttributeError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
        if not cases:
            raise ValueError("Dataset is empty")
        if len({c.case_id for c in cases}) != len(cases):
            raise ValueError("Duplicate case IDs")
        dataset = cls(tuple(cases), path, before)
        dataset.assert_unchanged()
        return dataset

    def select(self, ids: list[str] | tuple[str, ...] | None = None) -> tuple[Case, ...]:
        if ids is None:
            return self.cases
        ids = tuple(str(i) for i in ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate requested case IDs")
        lookup = {c.case_id: c for c in self.cases}
        missing = set(ids) - lookup.keys()
        if missing:
            raise ValueError(f"Unknown case IDs: {sorted(missing)}")
        return tuple(lookup[i] for i in ids)

    def assert_unchanged(self) -> None:
        if file_hash(self.source) != self.fingerprint:
            raise RuntimeError("Input dataset changed during the experiment; aborting")
