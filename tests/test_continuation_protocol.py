import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_evolution as evolution_fixtures
from test_evolution import TRAIN_IDS, ScriptedEvolution

api = evolution_fixtures.api
host = evolution_fixtures.host


def test_continuation_preserves_full_plan_and_uses_global_batch_index(api, host):
    plan = tuple(tuple(TRAIN_IDS[i : i + 3]) for i in range(0, 21, 3))
    settings = replace(host.settings, epochs=1, training_batches=plan, training_batch_offset=1)
    assert settings.batches_per_epoch == 7
    assert settings.iterations == 6
    assert settings.resolved()["training_batch_offset"] == 1
    host.settings = settings
    engine = host.build_engine(ScriptedEvolution(api, host))
    policy = engine.policies.task_selection
    cases = engine.scenario.train_cases
    assert engine.policies.budget.max_iterations == 6
    selection = policy.select(cases, 0)
    assert selection.case_ids == ("train-3", "train-4", "train-5")
    assert selection.provenance["global_iteration"] == 1
    assert selection.provenance["batch_index"] == 1
    assert policy.select(cases, 5).case_ids == ("train-18", "train-19", "train-20")
    with pytest.raises(ValueError, match="Training cases"):
        policy.select(cases[3:], 0)
    host.settings = replace(settings, training_batch_offset=2)
    with pytest.raises(ValueError, match="changed on resume"):
        host.build_engine(ScriptedEvolution(api, host))


@pytest.mark.parametrize("offset", [-1, True, 7])
def test_settings_reject_invalid_continuation_offset(api, host, tmp_path, monkeypatch, offset):
    from lrp_editing.evolution import settings as module

    model_root = tmp_path / "base-model"
    model_root.mkdir()
    config = replace(
        host.config,
        model=replace(host.config.model, local_files_only=True, name_or_path=str(model_root)),
    )
    monkeypatch.setattr(module, "load_config", lambda _: config)
    value = host.settings.resolved()
    value.pop("editing")
    value.update(
        editing_config="unused.json",
        development_size=2,
        epochs=1,
        training_batch_offset=offset,
        training_batches=[list(TRAIN_IDS[i : i + 3]) for i in range(0, 21, 3)],
    )
    path = tmp_path / "continuation.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="training_batch_offset"):
        module.load_settings(path)


def measurement_host(tmp_path, passed, valid=None):
    rows = [
        {"case_id": f"c{i}", "generation": {"token_ids": [10, i]}, "score": {"strict_prompt": flag}}
        for i, flag in enumerate(passed)
    ]
    observations = [
        SimpleNamespace(
            output=i,
            candidate_id="parent",
            case_id=f"c{i}",
            is_valid=True if valid is None else valid[i],
            score=float(flag),
        )
        for i, flag in enumerate(passed)
    ]
    calls, receipts = [], []

    def attributions(candidate_id, records):
        calls.append([r["case_id"] for r in records])
        result = []
        for row in records:
            path = tmp_path / (row["case_id"] + ".json")
            path.write_text("{}")
            result.append(
                SimpleNamespace(
                    case_id=row["case_id"],
                    status="provided",
                    graph_file=str(path),
                    graph_sha256=hashlib.sha256(b"{}").hexdigest(),
                )
            )
        return result

    host = SimpleNamespace(
        settings=SimpleNamespace(online_attribution={"all_cases": True}, training_batch_offset=1),
        read_artifact=lambda index: rows[index],
        attributions=attributions,
        store=SimpleNamespace(write_json=lambda name, value, **kwargs: receipts.append(value)),
    )
    context = SimpleNamespace(
        split="train",
        purpose="train_before",
        iteration=0,
        operation_id="continuation:iteration:0:train-before",
    )
    return host, observations, context, calls, receipts


def test_all_passed_batch_skips_lrp_with_exact_generation_receipt(tmp_path):
    from lrp_editing.evolution.lrp_measurements import attribute_training_batch

    host, observations, context, calls, receipts = measurement_host(tmp_path, [True, True])
    attribute_training_batch(host, "parent", observations, context)
    assert calls == []
    assert receipts[0]["status"] == "skipped_all_passed"
    assert receipts[0]["global_iteration"] == 1
    assert [row["strict_prompt"] for row in receipts[0]["cases"]] == [True, True]
    assert all("graph_file" not in row for row in receipts[0]["cases"])
    assert (
        receipts[0]["cases"][0]["generated_token_ids_sha256"]
        == hashlib.sha256(b"[10, 0]").hexdigest()
    )


def test_mixed_batch_attributes_every_case_including_passes(tmp_path):
    from lrp_editing.evolution.lrp_measurements import attribute_training_batch

    host, observations, context, calls, receipts = measurement_host(tmp_path, [True, False])
    attribute_training_batch(host, "parent", observations, context)
    assert calls == [["c0", "c1"]]
    assert receipts[0]["status"] == "measured"
    assert all(row["graph_sha256"] for row in receipts[0]["cases"])


def test_invalid_observation_cannot_be_skipped_as_all_passed(tmp_path):
    from lrp_editing.evolution.lrp_measurements import attribute_training_batch

    host, observations, context, calls, receipts = measurement_host(
        tmp_path, [True, True], valid=[True, False]
    )
    with pytest.raises(ValueError, match="valid"):
        attribute_training_batch(host, "parent", observations, context)
    assert not calls and not receipts


def test_full_training_guard_allows_official_gain_despite_repetition(api):
    from lrp_editing.evolution.runtime import NoRegressionImprovement

    def row(passed, response):
        return {
            "case_id": "target",
            "case_fingerprint": "same-input",
            "input": {"prompt": "say PASS"},
            "generation": {"response": response, "finish_reason": "eos"},
            "score": {"strict_prompt": passed, "strict_instructions": [passed]},
        }

    guards = {
        "parent": {"candidate_id": "parent", "records": [row(False, "FAIL")]},
        "child": {"candidate_id": "child", "records": [row(True, "PASS " * 100)]},
    }

    def evaluation(candidate, score):
        return SimpleNamespace(
            split="train",
            requested_case_ids=("target",),
            observations=(
                SimpleNamespace(
                    candidate_id=candidate,
                    case_id="target",
                    repetition=0,
                    score=score,
                    is_valid=True,
                    metadata={"training_guard": {"uri": candidate, "kind": "training-guard"}},
                ),
            ),
        )

    before, after = evaluation("parent", 0), evaluation("child", 1)
    assert (
        NoRegressionImprovement(guard_reader=lambda ref: guards[ref.uri], official_only=True)
        .compare(before, after)
        .accepted
    )
    assert (
        not NoRegressionImprovement(guard_reader=lambda ref: guards[ref.uri])
        .compare(before, after)
        .accepted
    )
