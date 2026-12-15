import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from external.debug_xai.current_weights import apply_parent, fingerprint
from lrp_editing.evolution.online import OnlineAttribution
from lrp_editing.graph_access import inspect_graph
from lrp_editing.io import file_hash


def test_cache_changes_when_weights_change_even_with_identical_answer():
    online = object.__new__(OnlineAttribution)
    online.host = SimpleNamespace(weights=SimpleNamespace(base_fingerprint="base"))
    online.config = {"fixed": True}
    online.implementation = "source-a"
    row = {"generation": {"raw_response": "same answer", "token_ids": [1, 2]}}
    base = online.key("parent-a", row)
    assert online.key("parent-a", row) == base
    assert online.key("parent-b", row) != base
    online.implementation = "source-b"
    assert online.key("parent-a", row) != base


def test_current_parent_overlay_verified_and_base_not_modified(tmp_path):
    model = torch.nn.Linear(2, 1, bias=False)
    original = model.weight.detach().clone()
    base = fingerprint(model)
    blob = tmp_path / "edited.safetensors"
    save_file({"value": original + 0.1}, blob)
    checksum = file_hash(blob)
    blob.rename(tmp_path / f"{checksum}.safetensors")
    components = {"weight": f"sha256:{checksum}", "__base_fingerprint__": base}
    manifest = tmp_path / "candidate.json"
    manifest.write_text(json.dumps(components))
    candidate = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                components, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
    )
    info = apply_parent(model, manifest, tmp_path, candidate)
    torch.testing.assert_close(model.weight, original + 0.1)
    assert info["loaded_fingerprint"] != info["base_fingerprint"] == base
    assert file_hash(tmp_path / f"{checksum}.safetensors") == checksum
    with pytest.raises(ValueError, match="checksum"):
        apply_parent(model, manifest, tmp_path, "sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="base weights"):
        apply_parent(model, manifest, tmp_path, candidate)


def test_new_regression_uses_edited_answer_and_scratch_manifest(tmp_path, dataset):
    from lrp_editing.attribution import Attribution
    from lrp_editing.evolution.edited_attribution import EditedAttribution

    case = dataset.select(["passing"])[0]
    changed = {"weight": "edited"}
    space = SimpleNamespace(capture=lambda: changed, absorb_session_originals=lambda _: None)
    host = SimpleNamespace(
        space=space, dataset=dataset, manifest={"splits": {"train": ["passing"]}}
    )
    requests = []

    def analyze(identity, row, *, weight_manifest):
        requests.append(
            (identity, row["generation"]["token_ids"], json.loads(weight_manifest.read_text()))
        )
        return Attribution(case.case_id, "provided", graph_file="new_graph", graph_sha256="hash")

    online = SimpleNamespace(root=tmp_path, host=host, analyze=analyze, event=lambda *a, **k: None)
    refresh = EditedAttribution(
        online, SimpleNamespace(revision=1), "parent", [Attribution(case.case_id, "not_required")]
    )
    row = {
        "case_id": case.case_id,
        "case_fingerprint": case.fingerprint,
        "generation": {"token_ids": [2, 4]},
        "score": {"strict_prompt": False},
    }
    with pytest.raises(ValueError, match="Only exposed training"):
        refresh.refresh([{**row, "case_id": "holdout"}])
    results, files = refresh.refresh([row])
    info = results[case.case_id]
    assert info["mode"] == "new_failure_on_edited_output"
    assert requests == [(info["candidate_id"], [2, 4], changed)] and case.case_id in files
    refresh.require_measured(changed)


def test_complete_graph_queries_page_zeros_and_signed_upstream_edges(tmp_path):
    matrix = np.array([[0, 0], [-2, 3]], dtype=np.float32)
    np.savez_compressed(tmp_path / "edges.npz", matrix=matrix)
    nodes = [
        {"id": f"{stage}:{index}", "relevance": float(index), "token_text": "x"}
        for stage in ("embedding", "L0.post")
        for index in range(2)
    ]
    graph = {
        "schema": "debug-xai.residual-token-dense-graph.v1",
        "nodes": nodes,
        "statistics": {"nodes": 4, "edges": 4},
        "metadata": {
            "current_parent": {"candidate_id": "parent"},
            "objective": "target_logit",
            "score": 1,
            "target": {"id": 3},
            "contrast": None,
            "num_tokens": 2,
            "stages": [{"id": "embedding"}, {"id": "L0.post"}],
            "tokens": [],
        },
        "transitions": [
            {
                "source": "embedding",
                "target": "L0.post",
                "file": "edges.npz",
                "sha256": file_hash(tmp_path / "edges.npz"),
            }
        ],
    }
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(graph))
    result = inspect_graph(path)
    assert result["output_node"] == "L0.post:1"
    incoming = inspect_graph(path, view="incoming", node_id="L0.post:1")
    assert [edge["weight"] for edge in incoming["edges"]] == [3, -2]
    zero = inspect_graph(path, view="edges", node_id="L0.post:0", limit=1)
    assert zero["edges"][0]["weight"] == 0 and zero["next_offset"] == 1
    assert inspect_graph(path, view="edges", node_id="L0.post:0", offset=1)["next_offset"] is None
    (tmp_path / "edges.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        inspect_graph(path, view="incoming", node_id="L0.post:1")
