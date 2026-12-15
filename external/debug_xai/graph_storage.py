"""Lossless graph storage and explicit full-node/selective-transition contracts.

This module deliberately has no torch/model imports so artifact validation never
starts inference or initializes CUDA.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def selected_transitions(stages, layers=None):
    pairs = list(zip(stages[:-1], stages[1:], strict=True))
    if layers is None:
        return pairs
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("transition_layers must contain distinct nonnegative decoder-block indices")
    if any(stage.get("site") != "post" for stage in stages[1:]):
        raise ValueError("Selective transition reconstruction requires block granularity")
    available = {stage["layer"] for stage in stages[1:]}
    if not set(layers) <= available:
        raise ValueError("Requested transition destination is outside the model's decoder blocks")
    return [(source, target) for source, target in pairs if target["layer"] in layers]


def transition_coverage(stages, layers, length):
    selected = selected_transitions(stages, layers)
    return {
        "schema": "debug-xai.transition-coverage.v1",
        "mode": "full" if layers is None else "selective_lazy",
        "full_model_forward_backward": True,
        "all_stage_nodes": True,
        "requested_layers": None if layers is None else sorted(layers),
        "computed_transitions": [{"source": a["id"], "target": b["id"]} for a, b in selected],
        "total_transitions": len(stages) - 1,
        "expected_stored_edges": len(selected) * length * length,
    }


def expected_transitions(metadata):
    stages = metadata["stages"]
    coverage = metadata.get("transition_coverage")
    if coverage is None:
        return [(a["id"], b["id"]) for a, b in zip(stages[:-1], stages[1:], strict=True)]
    if coverage.get("schema") != "debug-xai.transition-coverage.v1":
        raise ValueError("Unknown graph transition coverage schema")
    expected = transition_coverage(stages, coverage.get("requested_layers"), metadata["num_tokens"])
    if coverage != expected:
        raise ValueError("Graph transition coverage does not match the requested destination blocks")
    return [(item["source"], item["target"]) for item in expected["computed_transitions"]]


def validate_dense_graph(graph):
    if graph.get("schema") != "debug-xai.residual-token-dense-graph.v1":
        raise ValueError("Expected a lossless dense residual-token graph")
    meta = graph["metadata"]
    length = meta["num_tokens"]
    stages = meta["stages"]
    pairs = expected_transitions(meta)
    if type(length) is not int or length < 1 or len(stages) < 2:
        raise ValueError("Invalid dense graph dimensions")
    expected_nodes = {f"{stage['id']}:{i}" for stage in stages for i in range(length)}
    nodes = graph["nodes"]
    if (len(expected_nodes) != len(stages) * length or len(nodes) != len(expected_nodes)
            or {node["id"] for node in nodes} != expected_nodes
            or any(not math.isfinite(node.get("relevance", float("nan"))) for node in nodes)):
        raise ValueError("Graph must retain finite nodes for every token at every stage")
    if (meta["expected_nodes"] != len(expected_nodes)
            or meta["expected_edges"] != len(pairs) * length * length
            or graph["statistics"]["nodes"] != len(expected_nodes)
            or graph["statistics"]["edges"] != len(pairs) * length * length
            or graph["statistics"].get("transitions", len(pairs)) != len(pairs)
            or len(meta["exact_input_ids"]) != length
            or meta["pruning"]["node_threshold"] != 0
            or meta["pruning"]["edge_threshold"] != 0):
        raise ValueError("Current-parent dense graph coverage is incomplete")
    actual = [(item["source"], item["target"]) for item in graph["transitions"]]
    if actual != pairs or any(item["shape"] != [length, length] for item in graph["transitions"]):
        raise ValueError("Dense graph is missing or has unexpected requested transitions")
    return pairs


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_dense_graph(path, metadata, nodes, matrices):
    """Store complete matrices for precisely the declared transition scope."""
    path = Path(path)
    length = metadata["num_tokens"]
    expected = expected_transitions(metadata)
    all_pairs = [(a["id"], b["id"]) for a, b in
                 zip(metadata["stages"][:-1], metadata["stages"][1:], strict=True)]
    transitions = []
    nonzero = 0
    for index, (source, target, matrix) in enumerate(matrices):
        if index >= len(expected) or (source, target) != expected[index]:
            raise ValueError("Unexpected or duplicate graph transition")
        matrix = np.asarray(matrix)
        if matrix.shape != (length, length):
            raise ValueError("Incomplete dense connection matrix")
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite dense connection matrix")
        name = f"transition_{all_pairs.index((source, target)):03d}.npz"
        np.savez_compressed(path.parent / name, matrix=matrix)
        transitions.append({
            "source": source, "target": target, "file": name,
            "sha256": _sha(path.parent / name), "shape": list(matrix.shape), "dtype": str(matrix.dtype),
        })
        nonzero += int(np.count_nonzero(matrix))
        print(f"Graph transition {index + 1}/{len(expected)}: {source} -> {target}", flush=True)
    if len(transitions) != len(expected) or len(nodes) != len(metadata["stages"]) * length:
        raise ValueError("Missing requested transitions or incomplete all-stage node coverage")
    edges = len(transitions) * length * length
    statistics = {"nodes": len(nodes), "edges": edges, "nonzero_edges": nonzero,
                  "zero_edges": edges - nonzero, "transitions": len(transitions)}
    payload = {
        "schema": "debug-xai.residual-token-dense-graph.v1", "directed": True, "multigraph": False,
        "metadata": metadata, "nodes": nodes, "transitions": transitions, "statistics": statistics,
        "storage": "Lossless dense matrices including all zeros for declared transitions; no pruning or approximation.",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return statistics
