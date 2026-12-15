import json
from pathlib import Path

import pytest

from lrp_editing.data import Case, Dataset
from lrp_editing.evaluation import OfficialIFEval

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "temp/assets"
OFFICIAL = ASSETS / "ifeval/official"
pytestmark = pytest.mark.skipif(
    not (OFFICIAL / "provenance.json").is_file(),
    reason="Run python scripts/prepare_assets.py to enable official-checker integration tests",
)


def test_official_strict_loose_and_all_dataset_instruction_types():
    evaluator = OfficialIFEval(str(OFFICIAL), str(ASSETS / "nltk"))
    case = Case.from_dict(
        {
            "key": "official-check",
            "prompt": "Answer using lowercase letters only.",
            "instruction_id_list": ["change_case:english_lowercase"],
            "kwargs": [{}],
        }
    )
    score = evaluator.score(case, "HEADER\nlowercase answer")
    assert score.strict == (False,)
    assert score.loose == (True,)
    assert evaluator.score(case, "").strict == (False,)
    dataset = Dataset.load(ASSETS / "ifeval/input_data.jsonl")
    for case in dataset.cases:
        score = evaluator.score(case, "A short answer.")
        assert len(score.strict) == len(case.to_dict()["instruction_id_list"])
        assert score == evaluator.score(case, "A short answer.")


def test_official_checker_detects_modified_source(tmp_path):
    root = tmp_path / "official"
    package = root / "instruction_following_eval"
    package.mkdir(parents=True)
    (package / "evaluation_lib.py").write_text("raise AssertionError('must not import')\n")
    (root / "provenance.json").write_text(
        json.dumps(
            {
                "files": {"instruction_following_eval/evaluation_lib.py": "wrong"},
            }
        )
    )
    with pytest.raises(RuntimeError, match="source changed"):
        OfficialIFEval(str(root), str(ROOT / "data/nltk"))
