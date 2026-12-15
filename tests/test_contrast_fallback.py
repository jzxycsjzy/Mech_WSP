"""Synthetic localization/logits: no model weights or network transport."""

import json
from types import SimpleNamespace

import pytest
import torch

from lrp_editing.data import Case
from lrp_editing.evolution import online
from lrp_editing.evolution.copilot_localizer import parse_vote_response


@pytest.mark.parametrize("rank,token_id", [(0, 198), (1, 42), (-1, None)])
def test_localizer_contrast_is_selected_token_or_explicit_abstention(rank, token_id):
    candidates = [{"token_id": 198}, {"token_id": 42}, {"token_id": 73}]
    audit = parse_vote_response(
        "contrast_vote",
        json.dumps({"candidate_rank": rank, "explanation": "Local alternative"}),
        {"candidates": candidates, "eos_offer": "not_offered"},
        "candidate_rank",
        lambda choice: -1 <= choice < len(candidates),
    )
    assert audit["winner"] == rank and audit["valid_votes"] == 1
    assert audit["consensus"] is False
    assert audit["effective_decision"]["token_id"] == token_id
    assert audit["effective_decision"]["outcome"] == (
        "abstained" if rank == -1 else "concrete"
    )


@pytest.mark.parametrize("rank", [-2, 3, True, "0", None])
def test_invalid_localizer_choice_cannot_become_target_only_objective(rank):
    with pytest.raises(ValueError, match="outside"):
        parse_vote_response(
            "contrast_vote",
            json.dumps({"candidate_rank": rank, "explanation": "Invalid choice"}),
            {"candidates": [{"token_id": 198}], "eos_offer": "not_offered"},
            "candidate_rank",
            lambda choice: -1 <= choice < 1,
        )


END_PHRASE = "Required ending"
ENDING_CASE = Case.from_dict(
    {
        "key": 1,
        "prompt": "Finish the letter with the required phrase.",
        "instruction_id_list": ["startend:end_checker"],
        "kwargs": [{"end_phrase": END_PHRASE}],
    }
)


class Tokens:
    all_special_ids = [0, 3, 29, 30]
    eos_token_id = 29  # Distinct from the model's actual stop ID (0).
    pad_token_id = 0
    pieces = {0: "<end>", 3: "<prompt>", 5: "Letter.\n" + END_PHRASE, 31: "."}

    def encode(self, text, *, add_special_tokens):
        assert text == "<prompt>" and not add_special_tokens
        return [3]

    def decode(self, ids, *, skip_special_tokens=False, **kwargs):
        return "".join(
            self.pieces.get(int(i), "x")
            for i in ids
            if not (skip_special_tokens and int(i) in self.all_special_ids)
        )


class Logits:
    device = "cpu"

    def __init__(self):
        self.generation_config = SimpleNamespace(eos_token_id=0)

    def __call__(self, **kwargs):
        return SimpleNamespace(logits=torch.arange(3, 35).reshape(1, 1, 32))

    def generate(self, *, input_ids, **kwargs):
        assert input_ids[0, -1].item() not in Tokens.all_special_ids
        return input_ids


@pytest.fixture
def attribution(tmp_path):
    instance = object.__new__(online.OnlineAttribution)
    instance.root = tmp_path
    instance.config = {"vote_provider": "copilot_sdk", "device": "cpu", "chunk_size": 1, "max_tokens": 16}
    instance.implementation = "test-source"
    instance.host = SimpleNamespace(
        backend=SimpleNamespace(
            model=Logits(), tokenizer=Tokens(), _prompt_text=lambda c: "<prompt>"
        ),
        config=SimpleNamespace(model=SimpleNamespace(name_or_path="fake", dtype="float32")),
        space=SimpleNamespace(store_root=tmp_path, blob_root=tmp_path),
        settings=SimpleNamespace(threads=1),
        dataset=SimpleNamespace(select=lambda ids: [ENDING_CASE]),
        weights=SimpleNamespace(base_fingerprint="base"),
    )
    return instance


def test_exact_boundary_eos_is_sent_to_worker(attribution):
    # The full response fails because it continues; the exact prefix ends at the required phrase.
    prefix = "Letter.\n" + END_PHRASE
    row = {
        "case_id": "1",
        "case_fingerprint": ENDING_CASE.fingerprint,
        "generation": {
            "token_ids": [5, 31, 0],
            "raw_response": prefix + ".",
            "finish_reason": "eos",
        },
        "score": {"strict_instructions": [False]},
    }

    class EndingLocalizer:
        def vote(self, stage, prompt, payload, response_key, valid_choice):
            if stage == "error_vote":
                return parse_vote_response(
                    stage, '{"token_index": 1, "explanation": "Continues after required ending"}',
                    payload, response_key, valid_choice,
                )
            assert payload["formatted_prompt"] == "<prompt>"
            assert payload["completion_before_target"] == prefix
            assert payload["prefix_token_ids"] == [3, 5] and payload["target_token_id"] == 31
            candidates = payload["candidates"]
            assert len(candidates) == 9
            assert candidates[-1]["source"] == "boundary_eos" and candidates[-1]["token_id"] == 0
            assert [c["token_id"] for c in candidates[:-1]] == list(range(28, 20, -1))
            return parse_vote_response(
                stage, '{"candidate_rank": 8, "explanation": "End at the required phrase"}',
                payload, response_key, valid_choice,
            )

    def fake_graph(directory, request, expected):
        assert request["error_prefix"] == prefix and request["exact_input_ids"] == [3, 5]
        assert request["target_token_id"] == 31 and request["contrast_token_id"] == 0
        assert expected == 34 - 3
        graph_dir = directory / "fake_graph"
        graph_dir.mkdir()
        graph = {"schema": "fake", "metadata": {"score": expected}, "statistics": {}}
        (graph_dir / "attribution_graph.json").write_text(json.dumps(graph))
        return graph_dir, graph

    attribution.client = EndingLocalizer()
    attribution.run_graph = fake_graph
    graph = attribution.analyze("parent", row).graph
    audit = graph["contrast_vote"]
    assert audit["winner"] == 8 and audit["consensus"] is False
    assert audit["effective_decision"]["token_id"] == 0
    assert audit["effective_decision"]["eos_offer"] == "added_at_required_ending"
    # Reuse the verified receipt without new localization or graph computation.
    attribution.client = attribution.run_graph = None
    attribution.verify_graph = lambda d, p: json.loads((d / "attribution_graph.json").read_text())
    cached = attribution.analyze("parent", row).graph["contrast_vote"]
    assert cached == audit


def test_no_fabricated_eos_premature_eos_or_stop_alias_contrast(attribution):
    assert not online._required_ending_at_prefix(
        ENDING_CASE.to_dict(), {"strict_instructions": [False]}, END_PHRASE[:-1]
    )
    candidates, _ = attribution.contrast_candidates([3, 5], 31)
    assert len(candidates) == 8 and all(not c["is_eos"] for c in candidates)

    backend = attribution.host.backend
    backend.model.generation_config.eos_token_id = [0, 29, 0]
    candidates, _ = attribution.contrast_candidates([3, 5], 0, ending_boundary=True)
    assert all(c["token_id"] not in Tokens.all_special_ids for c in candidates)

    backend.model.generation_config.eos_token_id = backend.tokenizer.eos_token_id = None
    candidates, _ = attribution.contrast_candidates([3, 5], 31, ending_boundary=True)
    assert online._eos_offer(candidates, 31, [], True) == "missing_at_required_ending"
    assert all(not c["is_eos"] for c in candidates)


def test_v2_key_isolated_and_copied_v1_vote_is_rejected_unmodified(attribution, monkeypatch):
    current_key = attribution.key("parent", {})
    legacy = "ifeval-fixed-panel-complete-parent/v1"
    with monkeypatch.context() as m:
        m.setattr(online, "POLICY", legacy)
        assert attribution.key("parent", {}) != current_key
    path = attribution.root / "contrast_vote.json"
    old = json.dumps({"policy": legacy, "stage": "contrast_vote", "valid_votes": 3, "winner": -1})
    path.write_text(old)
    with pytest.raises(ValueError, match="Invalid completed vote"):
        attribution.vote(attribution.root, "contrast_vote")
    assert path.read_text() == old
