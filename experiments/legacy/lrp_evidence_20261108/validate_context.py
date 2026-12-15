"""Check real-model probes against independent LRP captures and causal anchors."""

import json
from pathlib import Path

import numpy as np
import torch

from lrp_editing.backends import TransformersBackend
from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.io import file_hash, write_json

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def main():
    torch.set_num_threads(4)
    config = load_config(ROOT / "configs/3272_none.json")
    dataset = Dataset.load(config.data.path)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    baseline = {
        row["case_id"]: row
        for row in map(
            json.loads,
            (Path(protocol["reference_baseline"]) / "baseline.jsonl").read_text().splitlines(),
        )
    }
    source = Path(config.model.name_or_path) / "model.safetensors"
    before = file_hash(source)
    backend = TransformersBackend(config.model, config.generation)
    name = "model.layers.27.mlp.down_proj"
    module = dict(backend.model.named_modules())[name]
    checks = []
    forward_calls = 0
    for case_id in protocol["case_ids"]:
        case = dataset.select([case_id])[0]
        evidence = json.loads(
            (ROOT / "projections" / case_id / "parameter_evidence.json").read_text()
        )
        meta = evidence["metadata"]
        response = baseline[case_id]["generation"]["raw_response"]
        assert response.startswith(meta["error_prefix"])
        captured = {}

        def capture(_, inputs, output, captured=captured):
            captured["inputs"] = inputs[0][0].detach().float().cpu().numpy().copy()

        handle = module.register_forward_hook(capture)
        try:
            result = backend.probe_context(
                case,
                response,
                len(meta["error_prefix"]),
                [name],
                [meta["target"]["text"], meta["contrast"]["text"]],
                prefix_key=True,
            )
        finally:
            handle.remove()
        forward_calls += 1
        assert result["context_sha256"] == meta["context_sha256"]
        score = result["token_logits"][0]["logit"] - result["token_logits"][1]["logit"]
        assert abs(score - meta["score"]) < 2e-5
        with np.load(ROOT / "projections" / case_id / "context_activations.npz") as arrays:
            reference = arrays[f"{name}.last_input"]
        vector = np.array(result["modules"][name]["input"], dtype=np.float32)
        np.testing.assert_allclose(vector, reference, atol=2e-5, rtol=2e-5)
        anchor_error = None
        if meta["error_prefix"]:
            initial = backend.probe_context(case, response, 0, [name])
            forward_calls += 1
            anchor = np.array(result["modules"][name]["prompt_anchor"]["input"], dtype=np.float32)
            initial_vector = np.array(initial["modules"][name]["input"], dtype=np.float32)
            np.testing.assert_allclose(anchor, initial_vector, atol=2e-5, rtol=2e-5)
            anchor_error = float(np.abs(anchor - initial_vector).max())
        key_record = result["modules"][name]["prefix_preserving_key"]
        if key_record["vector"] is not None:
            key = np.array(key_record["vector"], dtype=np.float32)
            products = captured["inputs"] @ key
            assert abs(float(products[-1]) - 1) < 1e-4
            assert float(np.abs(products[:-1]).max()) < 1e-4
        assert not module._forward_hooks
        checks.append(
            {
                "case_id": case_id,
                "context_hash_matches_graph": True,
                "objective_error": abs(score - meta["score"]),
                "projection_input_max_error": float(np.abs(vector - reference).max()),
                "causal_prompt_anchor_max_error": anchor_error,
                "prefix_key": {key: value for key, value in key_record.items() if key != "vector"},
            }
        )
    assert (
        file_hash(source)
        == before
        == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    )
    result = {
        "checks": checks,
        "forward_calls": forward_calls,
        "weights_unchanged": True,
        "source_sha256": before,
        "backend_sha256": file_hash(PROJECT / "src/lrp_editing/backends.py"),
    }
    write_json(ROOT / "context_validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
