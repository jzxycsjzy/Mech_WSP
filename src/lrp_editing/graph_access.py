"""Bounded queries over complete or selectively materialized residual-token graphs."""

import json
from pathlib import Path

import numpy as np

from .io import file_hash


def inspect_graph(path, *, view="summary", node_id=None, stage=None, offset=0, limit=12,
                  ensure_transition=None):
    if type(limit) is not int or not 1 <= limit <= 256:
        raise ValueError("limit must be 1..256")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be nonnegative")
    path = Path(path)
    graph = json.loads(path.read_text())
    if graph.get("schema") != "debug-xai.residual-token-dense-graph.v1":
        raise ValueError("Structured graph queries require a current-parent dense graph")
    metadata = graph["metadata"]
    if metadata.get("transition_coverage") is not None:
        from external.debug_xai.graph_storage import validate_dense_graph

        validate_dense_graph(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    common = {
        "candidate_id": metadata["current_parent"]["candidate_id"],
        "applies_to": "selected session parent, NOT modified trial weights",
        "objective": metadata["objective"],
        "score": metadata["score"],
        "target": metadata["target"],
        "contrast": metadata["contrast"],
        "transition_coverage": metadata.get("transition_coverage", {"mode": "full"}),
    }
    if view == "summary":
        layers = []
        for item in metadata["stages"]:
            group = [node for key, node in nodes.items() if key.rsplit(":", 1)[0] == item["id"]]
            peak = max(group, key=lambda node: abs(node["relevance"]))
            layers.append(
                {
                    "stage": item["id"],
                    "signed_sum": sum(n["relevance"] for n in group),
                    "absolute_sum": sum(abs(n["relevance"]) for n in group),
                    "peak_node": peak,
                }
            )
        return {
            **common,
            "statistics": graph["statistics"],
            "layers": layers,
            "tokens": metadata["tokens"][:limit],
            "output_node": f"{metadata['stages'][-1]['id']}:{metadata['num_tokens'] - 1}",
            "warning": "Ranks are summaries, not causal edit-location scores.",
        }
    if view == "nodes":
        group = [
            node for key, node in nodes.items() if stage is None or key.rsplit(":", 1)[0] == stage
        ]
        if not group:
            raise ValueError("Unknown or empty stage")
        group.sort(key=lambda node: (-abs(node["relevance"]), node["id"]))
        return {**common, "total": len(group), "nodes": group[offset : offset + limit]}
    if view not in ("incoming", "edges") or node_id not in nodes:
        raise ValueError("Use summary, nodes, or incoming/edges with a valid node_id")
    target_stage, target_index = node_id.rsplit(":", 1)
    transition = next(
        (item for item in graph["transitions"] if item["target"] == target_stage), None
    )
    archive_path = path
    transition_status = "prebuilt"
    if transition is None:
        stages = [item["id"] for item in metadata["stages"]]
        if target_stage == stages[0]:
            return {**common, "node": nodes[node_id], "total": 0, "edges": [],
                    "transition_status": "embedding_has_no_incoming_transition"}
        if ensure_transition is None:
            raise ValueError(f"Transition into {target_stage} is not computed; lazy reconstruction is unavailable")
        archive_path, transition = ensure_transition(path, target_stage)
        archive_path = Path(archive_path)
        if (transition["target"] != target_stage
                or transition["source"] != stages[stages.index(target_stage) - 1]):
            raise ValueError("Lazy reconstruction returned the wrong transition")
        transition_status = "lazy_cached"
    archive = (archive_path.parent / transition["file"]).resolve()
    if not archive.is_relative_to(archive_path.parent.resolve()):
        raise ValueError("Graph transition path escapes graph directory")
    if file_hash(archive) != transition["sha256"]:
        raise ValueError("Graph transition checksum mismatch")
    with np.load(archive, allow_pickle=False) as arrays:
        matrix = arrays["matrix"]
    length = metadata["num_tokens"]
    if matrix.shape != (length, length) or not np.isfinite(matrix).all():
        raise ValueError("Invalid complete graph matrix")
    row = matrix[int(target_index)]
    order = np.argsort(-np.abs(row), kind="stable") if view == "incoming" else np.arange(length)
    edges = []
    for index in order[offset : offset + limit]:
        source_id = f"{transition['source']}:{int(index)}"
        edges.append(
            {
                "source": nodes[source_id],
                "target": node_id,
                "weight": float(row[index]),
            }
        )
    return {
        **common,
        "node": nodes[node_id],
        "total": length,
        "edges": edges,
        "transition_status": transition_status,
        "ordering": "absolute weight" if view == "incoming" else "source token position",
        "next_offset": offset + len(edges) if offset + len(edges) < length else None,
    }
