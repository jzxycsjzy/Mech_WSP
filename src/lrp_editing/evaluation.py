import importlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .data import Case
from .io import file_hash


@dataclass(frozen=True)
class Score:
    strict: tuple[bool, ...]
    loose: tuple[bool, ...]

    def to_dict(self) -> dict:
        return {
            "strict_prompt": all(self.strict),
            "loose_prompt": all(self.loose),
            "strict_instructions": list(self.strict),
            "loose_instructions": list(self.loose),
        }


class Evaluator(Protocol):
    name: str

    def score(self, case: Case, response: str) -> Score: ...


class OfficialIFEval:
    name = "google-research/instruction_following_eval"

    def __init__(self, source_root: str, nltk_data: str):
        root = Path(source_root).resolve()
        module_path = root / "instruction_following_eval" / "evaluation_lib.py"
        if not module_path.is_file():
            raise RuntimeError(
                "Official IFEval is missing. Run: lrp-edit prepare-ifeval --config ..."
            )
        provenance_path = root / "provenance.json"
        if not provenance_path.is_file():
            raise RuntimeError("Official evaluator provenance missing; run prepare-ifeval")
        self.provenance = json.loads(provenance_path.read_text())
        for relative, digest in self.provenance["files"].items():
            source = (root / relative).resolve()
            if not source.is_relative_to(root) or file_hash(source) != digest:
                raise RuntimeError(f"Official evaluator source changed: {relative}")
        import nltk
        from langdetect import DetectorFactory

        nltk.data.path.insert(0, str(Path(nltk_data).resolve()))
        DetectorFactory.seed = 0
        sys.path.insert(0, str(root))
        self.module = importlib.import_module("instruction_following_eval.evaluation_lib")
        if Path(self.module.__file__).resolve() != module_path:
            raise RuntimeError("A different IFEval installation is already loaded")

    def score(self, case: Case, response: str) -> Score:
        value = case.to_dict()
        inp = self.module.InputExample(
            **{k: value[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
        )
        state = random.getstate()
        try:
            # Some official checkers choose defaults randomly; pair strict/loose deterministically.
            seed = int(case.fingerprint[:16], 16)
            random.seed(seed)
            strict = self.module.test_instruction_following_strict(inp, {inp.prompt: response})
            random.seed(seed)
            loose = self.module.test_instruction_following_loose(inp, {inp.prompt: response})
        finally:
            random.setstate(state)
        return Score(
            tuple(bool(x) for x in strict.follow_instruction_list),
            tuple(bool(x) for x in loose.follow_instruction_list),
        )


@dataclass(frozen=True)
class Generation:
    case_id: str
    response: str
    raw_response: str
    generated_tokens: int
    finish_reason: str
    reasoning: str = ""
    token_ids: tuple[int, ...] | None = None
    provenance: dict | None = None


def record(case: Case, generation: Generation, score: Score) -> dict:
    if generation.case_id != case.case_id:
        raise ValueError("Backend returned the wrong case ID")
    if len(score.strict) != len(case.to_dict()["instruction_id_list"]):
        raise ValueError("Evaluator returned an invalid instruction count")
    if len(score.strict) != len(score.loose):
        raise ValueError("Strict and loose instruction counts differ")
    generated = asdict(generation)
    if generation.provenance is None:
        generated.pop("provenance")
    return {
        "case_id": case.case_id,
        "case_fingerprint": case.fingerprint,
        "input": case.to_dict(),
        "generation": generated,
        "score": score.to_dict(),
    }


def metrics(records: list[dict]) -> dict:
    count = len(records)
    total = sum(len(r["score"]["strict_instructions"]) for r in records)
    result = {"cases": count, "instructions": total}
    for mode in ("strict", "loose"):
        passed = sum(r["score"][f"{mode}_prompt"] for r in records)
        followed = sum(sum(r["score"][f"{mode}_instructions"]) for r in records)
        result[f"{mode}_prompt_accuracy"] = passed / count if count else None
        result[f"{mode}_instruction_accuracy"] = followed / total if total else None
    return result


def paired_comparison(before: list[dict], after: list[dict]) -> dict:
    left = {r["case_id"]: r for r in before}
    right = {r["case_id"]: r for r in after}
    if left.keys() != right.keys() or len(left) != len(before) or len(right) != len(after):
        raise ValueError("Paired comparisons require identical, unique case IDs")
    if any(left[k]["case_fingerprint"] != right[k]["case_fingerprint"] for k in left):
        raise ValueError("Cannot compare changed inputs")
    fixed, regressed = [], []
    for key in left:
        was = left[key]["score"]["strict_prompt"]
        now = right[key]["score"]["strict_prompt"]
        if now and not was:
            fixed.append(key)
        if was and not now:
            regressed.append(key)
    return {
        "before": metrics(before),
        "after": metrics(after),
        "fixed_case_ids": fixed,
        "regressed_case_ids": regressed,
        "net_fixed": len(fixed) - len(regressed),
    }
