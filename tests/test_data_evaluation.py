import json
from dataclasses import FrozenInstanceError

import pytest

from lrp_editing.config import load_config
from lrp_editing.data import Case, Dataset
from lrp_editing.evaluation import Generation, Score, metrics, paired_comparison, record


def test_dataset_copies_and_source_integrity(dataset):
    case = dataset.cases[0]
    copy = case.to_dict()
    copy["prompt"] = "modified"
    copy["kwargs"][0]["injected"] = True
    assert case.prompt != "modified"
    assert case.to_dict()["kwargs"] == [{}]
    with pytest.raises(FrozenInstanceError):
        case._json = "{}"
    dataset.source.write_text(dataset.source.read_text() + "\n")
    with pytest.raises(RuntimeError, match="changed"):
        dataset.assert_unchanged()


def test_case_selection_duplicate_ids_and_invalid_input(dataset, tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        dataset.select(["not-found"])
    with pytest.raises(ValueError, match="Duplicate"):
        dataset.select(["smoke-1", "smoke-1"])
    row = dataset.cases[0].to_dict()
    row["kwargs"] = []
    with pytest.raises(ValueError):
        Case.from_dict(row)
    path = tmp_path / "duplicates.jsonl"
    path.write_text(dataset.cases[0]._json + "\n" + dataset.cases[0]._json + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        Dataset.load(path)


def test_metrics_are_instruction_weighted_and_comparison_is_paired(dataset):
    case = dataset.cases[0]
    expanded = case.to_dict()
    expanded["key"] = "two"
    expanded["instruction_id_list"] *= 2
    expanded["kwargs"] *= 2
    second = Case.from_dict(expanded)
    first = record(case, Generation(case.case_id, "A", "A", 1, "eos"), Score((True,), (True,)))
    failing = record(
        second, Generation("two", "B", "B", 1, "eos"), Score((True, False), (True, True))
    )
    assert metrics([first, failing])["strict_instruction_accuracy"] == 2 / 3
    fixed = record(second, Generation("two", "C", "C", 1, "eos"), Score((True, True), (True, True)))
    comparison = paired_comparison([first, failing], [fixed, first])
    assert comparison["fixed_case_ids"] == ["two"]
    with pytest.raises(ValueError, match="identical"):
        paired_comparison([first], [fixed])
    assert metrics([])["strict_prompt_accuracy"] is None


def test_config_paths_unknown_fields_and_private_holdouts(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"data": {"path": "cases.jsonl", "holdout_case_ids": [1]}}))
    config = load_config(path)
    assert config.data.path == str(tmp_path / "cases.jsonl")
    assert config.data.holdout_case_ids == ("1",)
    path.write_text('{"editor":{"max_forward_passes":0}}')
    with pytest.raises(ValueError, match="positive"):
        load_config(path)
    path.write_text('{"data":{"edit_case_ids":["1"],"holdout_case_ids":["1"]}}')
    with pytest.raises(ValueError, match="overlap"):
        load_config(path)
    path.write_text('{"generation":{"temperature":1}}')
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)


@pytest.mark.parametrize("profile", ["mit_exp8_ifeval", "mit_exp8_evidence", "mechanism_v1"])
def test_mit_prompt_requires_matching_enforced_edit_policy(tmp_path, profile):
    path = tmp_path / "config.json"
    value = {"editor": {"prompt_template": profile}, "weights": {"edit_policy": "unrestricted"}}
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="requires"):
        load_config(path)
    value["weights"] = {"edit_policy": "mit_exp8"}
    path.write_text(json.dumps(value))
    assert load_config(path).weights.edit_policy == "mit_exp8"


def test_legacy_template_can_explicitly_disable_numerical_worker(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"editor":{"prompt_template":"legacy","numeric_python":null}}')
    assert load_config(path).editor.numeric_python is None
    path.write_text('{"editor":{"numeric_python":null}}')
    with pytest.raises(ValueError, match="mechanism_v1 requires numeric_python"):
        load_config(path)


@pytest.mark.parametrize(
    "config",
    [
        {"generation": {"enable_thinking": "false"}},
        {"data": {"holdout_case_ids": None}},
        {"editor": {"timeout_seconds": float("nan")}},
        {"editor": {"max_rounds": True}},
        {"generation": {"seed": -1}},
        {"editor": {"prompt_template": "typo"}},
        {"editor": {"context_probes": True, "prompt_template": "legacy"}},
        {"editor": {"context_probes": 1}},
        {"weights": {"edit_policy": "typo"}},
    ],
)
def test_invalid_config_types_fail_before_loading_model(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_config(path)
