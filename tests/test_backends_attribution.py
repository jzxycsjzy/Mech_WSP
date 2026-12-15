import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from lrp_editing.attribution import ArtifactAttribution
from lrp_editing.backends import TransformersBackend, split_response
from lrp_editing.config import GenerationConfig, ModelConfig, WeightConfig
from lrp_editing.evaluation import Generation
from lrp_editing.evidence import build_packet
from lrp_editing.io import file_hash
from lrp_editing.weights import WeightStore


@pytest.fixture
def tiny_qwen(tmp_path):
    torch.manual_seed(0)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "PASS": 3, "Case": 4, "say": 5, ".": 6}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    )
    wrapped.chat_template = "{{ messages[0]['content'] }}"
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=2,
        pad_token_id=1,
    )
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    path = tmp_path / "tiny-qwen"
    model.save_pretrained(path, safe_serialization=True)
    wrapped.save_pretrained(path)
    return ModelConfig(name_or_path=str(path), local_files_only=True)


def test_qwen_generation_edit_reload_checkpoint_and_export(tiny_qwen, dataset, tmp_path):
    config = GenerationConfig(max_new_tokens=1)
    backend = TransformersBackend(tiny_qwen, config)
    token = backend.resolve_tokens(["PASS"])["tokens"][0]
    assert token["single_token"] and token["token_ids"] == [3]
    assert token["roundtrip"] == "PASS"
    cases = dataset.select(["smoke-1"])
    source_weights = Path(tiny_qwen.name_or_path) / "model.safetensors"
    before_hash = file_hash(source_weights)
    baseline = backend.generate(cases)[0]
    assert backend.generate(cases)[0] == baseline
    vector = backend.activations(cases[0], [2])["hidden_states"]["2"]
    # This low-level checkpoint test deliberately changes the synthetic output head.
    weights = WeightStore(
        backend.model, backend.identity, tmp_path / "edits",
        WeightConfig(edit_policy="unrestricted"),
    )
    weights.edit_weight(
        "lm_head.weight",
        "set",
        [vector],
        "Make PASS highest logit for fixed case",
        [[3, 4], [0, 16]],
    )
    backend.reload_weights(weights.revision)
    assert backend.generate(cases)[0].response == "PASS"
    assert baseline.response != "PASS"
    checkpoint = weights.checkpoint("candidate")
    weights.reset()
    assert backend.generate(cases)[0] == baseline
    weights.load_checkpoint(Path(checkpoint["path"]))
    assert backend.generate(cases)[0].response == "PASS"
    backend.export(tmp_path / "exported")
    restored = TransformersBackend(
        replace(tiny_qwen, name_or_path=str(tmp_path / "exported")), config
    )
    assert restored.generate(cases)[0].response == "PASS"
    assert file_hash(source_weights) == before_hash


def test_edited_evaluation_recomputes_real_lrp_and_never_serves_stale_graph(
    tiny_qwen, dataset, tmp_path
):
    import sys
    from types import SimpleNamespace

    from lrp_editing.attribution import Attribution
    from lrp_editing.config import EditorConfig
    from lrp_editing.evaluation import Score
    from lrp_editing.evolution.edited_attribution import EditedAttribution
    from lrp_editing.evolution.online import OnlineAttribution
    from lrp_editing.evolution.upstream import activate
    from lrp_editing.tools import EditingTools

    upstream = Path(__file__).resolve().parents[1] / "external/AutoSaddler"
    if sys.version_info < (3, 12) or not upstream.is_dir():
        pytest.skip("Optional local AutoSaddler integration")
    activate(upstream)
    from lrp_editing.evolution.space import WeightSpace

    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    # The synthetic output-head intervention isolates the LRP recomputation contract.
    limits = WeightConfig(edit_policy="unrestricted")
    global_weights = WeightStore(backend.model, backend.identity, tmp_path / "host", limits)
    scratch = WeightStore(backend.model, backend.identity, tmp_path / "trial", limits)
    space = WeightSpace(global_weights, backend, tmp_path / "state")
    parent = space.seed().candidate_id
    case = dataset.select(["smoke-1"])[0]
    ids = [4, 5]
    config = {
        "device": "cpu",
        "chunk_size": 8,
        "max_tokens": 64,
        "timeout_seconds": 90,
        "vote_provider": "copilot_sdk",
    }
    host = SimpleNamespace(
        backend=backend,
        space=space,
        dataset=dataset,
        manifest={"splits": {"train": [case.case_id]}},
        config=SimpleNamespace(model=tiny_qwen),
        store=SimpleNamespace(run_dir=tmp_path),
        settings=SimpleNamespace(online_attribution=config, threads=1),
    )
    online = OnlineAttribution(host)
    run = online.root / "parent"
    run.mkdir()
    request = {
        "model": tiny_qwen.name_or_path,
        "prompt": "Case say",
        "error_prefix": "",
        "target_token": "[UNK]",
        "target_token_id": 0,
        "contrast_token_id": 3,
        "exact_input_ids": ids,
        "parent_manifest": str(space.store_root / parent[7:] / "candidate.json"),
        "blob_root": str(space.blob_root),
        "candidate_id": parent,
        "device": "cpu",
        "dtype": "float32",
        "granularity": "block",
        "chunk_size": 8,
        "threads": 1,
        "max_tokens": 64,
        "graph_format": "dense_npz",
    }
    graph_dir, _ = online.run_graph(run, request, 0)
    graph_file = graph_dir / "attribution_graph.json"
    anchor = Attribution(
        case.case_id, "provided", graph_file=str(graph_file), graph_sha256=file_hash(graph_file)
    )
    refresh = EditedAttribution(online, scratch, parent, [anchor])
    tools = EditingTools(
        scratch,
        backend,
        SimpleNamespace(score=lambda *_: Score((True,), (True,))),
        dataset,
        [case.case_id],
        [],
        EditorConfig(),
        [anchor],
        edited_attribution=refresh,
    )
    # Negative contrast-row edit changes the fixed-prefix objective. Even a now-passing
    # answer must run the backward pass; an original-only evaluation cannot certify it.
    scratch.edit_weight("lm_head.weight", "set", -1, "contrast intervention", [[3, 4], [0, 1]])
    assert not tools.dispatch("inspect_attribution", {"case_id": case.case_id})["ok"]
    space.absorb_session_originals(scratch)
    with pytest.raises(ValueError, match="successful edited attribution"):
        refresh.require_measured(space.capture())
    args = {"case_ids": [case.case_id], "variant": "both"}
    result = tools.evaluate_cases(**args)
    assert "attribution" not in result["original"]
    evidence = result["edited"]["attribution"][case.case_id]
    assert evidence["mode"] == "matched_parent_objective" and evidence["candidate_id"] != parent
    assert evidence["edited_score"] != evidence["parent_score"] and evidence["contrast_id"] == 3
    current = tools.inspect_attribution(case.case_id)
    assert current["candidate_id"] == evidence["candidate_id"]
    assert current["score"] == evidence["edited_score"]
    refresh.require_measured(space.capture())
    assert (
        tools.evaluate_cases([case.case_id], "edited")["edited"]["attribution"][case.case_id]
        == evidence
    )
    assert len(list((online.root / "matched_trials").glob("*/graph_attempt_*"))) == 1
    scratch.reset()
    assert not tools.dispatch("read_attribution_file", {"case_id": case.case_id})["ok"]
    restored = tools.evaluate_cases([case.case_id], "edited")["edited"]["attribution"][case.case_id]
    assert restored["candidate_id"] == parent and restored["graph_sha256"] == anchor.graph_sha256


def test_overlong_case_is_not_silently_truncated(tiny_qwen, dataset):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=128))
    with pytest.raises(ValueError, match="no truncation"):
        backend.generate(dataset.select(["smoke-1"]))


def test_batch_diagnostics_match_forward_and_keep_hooks_and_inputs_unchanged(tiny_qwen, dataset):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    case = dataset.select(["smoke-1"])[0]
    name = "model.layers.0.mlp.down_proj"
    result = backend.diagnose_contexts(
        {case.case_id: case},
        [{"case_id": case.case_id, "continuation": " PASS PASS"}],
        [name],
        [0, 2],
    )
    arrays = result["arrays"]
    ids = torch.tensor(arrays["context_0/token_ids"])[None]
    with torch.inference_mode():
        expected = backend.model(input_ids=ids, use_cache=False).logits[0].log_softmax(-1)
    actual = expected[:-1].gather(1, ids[0, 1:, None]).squeeze(1)
    torch.testing.assert_close(torch.from_numpy(arrays["context_0/token_logprobs"]), actual)
    assert arrays[f"context_0/{name}/input"].shape == (ids.shape[1], 32)
    assert arrays["context_0/hidden_2"].shape == (ids.shape[1], 16)
    assert not dict(backend.model.named_modules())[name]._forward_hooks
    assert all(parameter.grad is None for parameter in backend.model.parameters())
    with pytest.raises(ValueError, match="authorized"):
        backend.diagnose_contexts(
            {case.case_id: case},
            [{"case_id": "holdout", "continuation": ""}],
            [name],
            [],
        )
    with pytest.raises(ValueError, match="no truncation"):
        backend.diagnose_contexts(
            {case.case_id: case},
            [{"case_id": case.case_id, "continuation": " PASS" * 200}],
            [name],
            [],
        )


def test_context_probe_matches_forward_and_causal_prompt_anchor(tiny_qwen, dataset):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    case = dataset.select(["smoke-1"])[0]
    name = "model.layers.0.mlp.down_proj"
    module = dict(backend.model.named_modules())[name]
    observed = {}

    def capture(_, inputs, output):
        observed["input"] = inputs[0][0, -1].clone()
        observed["output"] = output[0, -1].clone()
        observed["all_inputs"] = inputs[0][0].clone()

    handle = module.register_forward_hook(capture)
    text = backend._prompt_text(case) + " PASS"
    inputs = backend.tokenizer(
        text, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False
    )
    with torch.inference_mode():
        expected_logits = backend.model(**inputs, use_cache=False).logits[0, -1]
    handle.remove()
    before = file_hash(Path(tiny_qwen.name_or_path) / "model.safetensors")
    result = backend.probe_context(case, " PASS PASS", 5, [name], ["PASS"], prefix_key=True)
    vectors = result["modules"][name]
    torch.testing.assert_close(torch.tensor(vectors["input"]), observed["input"])
    torch.testing.assert_close(torch.tensor(vectors["output"]), observed["output"])
    assert result["token_logits"][0]["logit"] == float(expected_logits[3])
    key = torch.tensor(vectors["prefix_preserving_key"]["vector"])
    torch.testing.assert_close(
        observed["all_inputs"][:-1] @ key,
        torch.zeros(len(inputs.input_ids[0]) - 1),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(observed["input"] @ key, torch.tensor(1.0), atol=1e-5, rtol=0)
    initial = backend.probe_context(case, " PASS PASS", 0, [name])
    torch.testing.assert_close(
        torch.tensor(vectors["prompt_anchor"]["input"]),
        torch.tensor(initial["modules"][name]["input"]),
    )
    assert result["prefix_text"] == " PASS"
    assert not module._forward_hooks
    assert all(parameter.grad is None for parameter in backend.model.parameters())
    assert file_hash(Path(tiny_qwen.name_or_path) / "model.safetensors") == before
    with pytest.raises(ValueError, match="token boundary"):
        backend.probe_context(case, " PASS PASS", 2, [name])
    with pytest.raises(ValueError, match="internal projection"):
        backend.probe_context(case, " PASS PASS", 0, ["lm_head"])
    with pytest.raises(ValueError, match="exactly one"):
        backend.probe_context(case, " PASS PASS", 0, [name], ["PASS PASS"])


def test_context_probe_removes_hooks_on_failed_forward(tiny_qwen, dataset, monkeypatch):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    case = dataset.select(["smoke-1"])[0]
    name = "model.layers.0.self_attn.o_proj"
    module = dict(backend.model.named_modules())[name]

    def fail(*args, **kwargs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(backend.model, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        backend.probe_context(case, "", 0, [name])
    assert not module._forward_hooks


def test_prefix_key_edit_changes_target_but_preserves_earlier_predictions(tiny_qwen, dataset):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    case = dataset.select(["smoke-1"])[0]
    name = "model.layers.0.mlp.down_proj"
    module = dict(backend.model.named_modules())[name]
    with torch.no_grad():
        backend.model.lm_head.weight.normal_(mean=0, std=0.1)
    result = backend.probe_context(case, " PASS PASS", 5, [name], prefix_key=True)
    key = torch.tensor(result["modules"][name]["prefix_preserving_key"]["vector"])
    inputs = backend.tokenizer(
        backend._prompt_text(case) + " PASS",
        return_tensors="pt",
        return_token_type_ids=False,
        add_special_tokens=False,
    )
    with torch.inference_mode():
        before = backend.model(**inputs, use_cache=False).logits.clone()
        left = torch.linspace(-0.1, 0.1, module.out_features)
        module.weight.add_(1e-3 * torch.outer(left, key))
        after = backend.model(**inputs, use_cache=False).logits
    torch.testing.assert_close(before[:, :-1], after[:, :-1], atol=2e-5, rtol=2e-5)
    assert (after[:, -1] - before[:, -1]).abs().max() > 1e-5


def test_model_sampling_defaults_cannot_override_greedy(tiny_qwen, dataset, monkeypatch):
    backend = TransformersBackend(tiny_qwen, GenerationConfig(max_new_tokens=1))
    backend.model.generation_config.do_sample = True
    backend.model.generation_config.temperature = 0.6
    backend.model.generation_config.top_p = 0.95
    observed = []
    original = backend.model._sample

    def capture(self, *args, **kwargs):
        observed.append(kwargs["generation_config"].do_sample)
        return original(*args, **kwargs)

    monkeypatch.setattr(type(backend.model), "_sample", capture)
    backend.generate(dataset.select(["smoke-1"]))
    assert observed == [False]


@pytest.mark.parametrize(
    "raw,thinking,expected",
    [
        ("<think>reason</think>\nPASS", True, ("PASS", "reason")),
        ("reason</think>\nPASS", True, ("PASS", "reason")),
        ("unfinished thoughts", True, ("", "unfinished thoughts")),
        ("  raw answer\n", False, ("  raw answer\n", "")),
    ],
)
def test_thinking_is_never_scored_as_answer(raw, thinking, expected):
    assert split_response(raw, thinking) == expected


def test_attribution_checks_fingerprint_response_and_paths(dataset, tmp_path):
    case = dataset.cases[0]
    response = Generation(case.case_id, "FAIL", "FAIL", 1, "eos")
    (tmp_path / "graph.json").write_text('{"nodes":[],"edges":[]}')
    entry = {
        "case_fingerprint": case.fingerprint,
        "raw_response": response.raw_response,
        "graph": "graph.json",
    }
    index = tmp_path / "index.json"
    index.write_text(json.dumps({case.case_id: entry}))
    provider = ArtifactAttribution(str(tmp_path))
    assert provider.analyze(case, response).status == "provided"
    with pytest.raises(ValueError, match="response mismatch"):
        provider.analyze(case, replace(response, raw_response="other"))
    entry["graph"] = "../outside.json"
    index.write_text(json.dumps({case.case_id: entry}))
    with pytest.raises(ValueError, match="inside"):
        ArtifactAttribution(str(tmp_path)).analyze(case, response)
    entry["case_fingerprint"] = "wrong-case"
    index.write_text(json.dumps({case.case_id: entry}))
    with pytest.raises(ValueError, match="fingerprint"):
        ArtifactAttribution(str(tmp_path)).analyze(case, response)


def test_large_graph_is_preserved_as_a_complete_file(dataset, tmp_path):
    case = dataset.cases[0]
    response = Generation(case.case_id, "FAIL", "FAIL", 1, "eos")
    graph = {"nodes": [{"token": i, "relevance": 1.0} for i in range(5000)], "edges": []}
    path = tmp_path / "full_graph.json"
    path.write_text(json.dumps(graph))
    assert path.stat().st_size > 100_000
    (tmp_path / "index.json").write_text(
        json.dumps(
            {
                case.case_id: {
                    "case_fingerprint": case.fingerprint,
                    "raw_response": response.raw_response,
                    "graph": path.name,
                },
            }
        )
    )
    artifact = ArtifactAttribution(str(tmp_path)).analyze(case, response)
    assert artifact.graph is None
    assert artifact.graph_file == str(path)
    assert artifact.graph_sha256 == file_hash(path)
    assert json.loads(Path(artifact.graph_file).read_text()) == graph


def test_evidence_packet_selects_signed_cross_token_edges_without_mutating_graph(tmp_path):
    nodes = [
        {
            "id": "embedding:0",
            "layer": -1,
            "site": "embedding",
            "token_index": 0,
            "token_text": "wrong",
            "relevance": 3.0,
        },
        {
            "id": "embedding:1",
            "layer": -1,
            "site": "embedding",
            "token_index": 1,
            "token_text": "right",
            "relevance": -2.0,
        },
        {
            "id": "L0.post:1",
            "layer": 0,
            "site": "post",
            "token_index": 1,
            "token_text": "right",
            "relevance": 1.0,
        },
        {
            "id": "L0.post:0",
            "layer": 0,
            "site": "post",
            "token_index": 0,
            "token_text": "wrong",
            "relevance": -1.0,
        },
    ]
    metadata = {
        "objective": "target_logit_minus_contrast_logit",
        "score": 1.0,
        "target": {"text": "wrong"},
        "contrast": {"text": "right"},
        "prompt": "prompt",
        "error_prefix": "",
        "context_sha256": "context",
        "logit_position": 1,
        "predicted_token_position": 2,
        "num_tokens": 2,
    }
    graph = {
        "metadata": metadata,
        "nodes": nodes,
        "edges": [
            {"source": "embedding:0", "target": "L0.post:1", "weight": 3.0},
            {"source": "embedding:1", "target": "L0.post:1", "weight": 99.0},
            {"source": "embedding:1", "target": "L0.post:0", "weight": -2.0},
        ],
    }
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(graph))
    digest = file_hash(path)
    packet = build_packet(path)
    selected = packet["cross_token_edges_to_error_position"]
    assert [edge["weight"] for edge in selected["positive"]] == [3.0]
    assert selected["negative"] == []
    assert packet["cross_token_edges_any_position"]["negative"][0]["weight"] == -2.0
    assert packet["raw_files"]["block_graph"]["sha256"] == digest == file_hash(path)
    assert packet["projection_evidence"] is None
