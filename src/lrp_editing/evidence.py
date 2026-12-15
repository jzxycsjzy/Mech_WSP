"""Compact, explicitly selected views of immutable offline attribution artifacts."""

import heapq
import json
import math
from pathlib import Path

from .io import file_hash


def _signed(items, key, count):
    items = list(items)
    if not all(math.isfinite(key(item)) for item in items):
        raise ValueError("Nonfinite evidence score")
    return {
        "positive": heapq.nlargest(count, (x for x in items if key(x) > 0), key=key),
        "negative": heapq.nsmallest(count, (x for x in items if key(x) < 0), key=key),
    }


def build_packet(graph_file: Path, projection_dir: Path | None = None) -> dict:
    graph_file = Path(graph_file).resolve()
    graph = json.loads(graph_file.read_text(encoding="utf-8"))
    metadata = graph["metadata"]
    nodes = {node["id"]: node for node in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("Graph contains duplicate node IDs")
    position = metadata["logit_position"]

    def node_brief(node):
        return {
            key: node[key]
            for key in ("id", "layer", "site", "token_index", "token_text", "relevance")
        }

    cross = []
    for edge in graph["edges"]:
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        if source["token_index"] != target["token_index"]:
            cross.append(edge)

    def edges_brief(edges):
        return {
            sign: [
                {
                    "source": node_brief(nodes[edge["source"]]),
                    "target": node_brief(nodes[edge["target"]]),
                    "weight": edge["weight"],
                }
                for edge in selected
            ]
            for sign, selected in _signed(edges, lambda edge: edge["weight"], 8).items()
        }

    stages = {}
    for node in nodes.values():
        key = (node["layer"], node["site"])
        stage = stages.setdefault(
            key,
            {"layer": key[0], "site": key[1], "relevance_sum": 0.0, "last_position": 0.0},
        )
        stage["relevance_sum"] += node["relevance"]
        if node["token_index"] == position:
            stage["last_position"] = node["relevance"]
    packet = {
        "schema": "debug-xai.evidence-packet.v1",
        "scope": "Selected evidence; not the complete graph and not causal effects.",
        "objective": {
            key: metadata[key]
            for key in (
                "objective",
                "score",
                "target",
                "contrast",
                "prompt",
                "error_prefix",
                "context_sha256",
                "logit_position",
                "predicted_token_position",
                "num_tokens",
            )
        },
        "sign_semantics": "Positive supports target relative to contrast; negative opposes.",
        "stage_totals": list(stages.values()),
        "input_tokens": {
            sign: [node_brief(node) for node in selected]
            for sign, selected in _signed(
                (node for node in nodes.values() if node["site"] == "embedding"),
                lambda node: node["relevance"],
                8,
            ).items()
        },
        "cross_token_edges_to_error_position": edges_brief(
            edge for edge in cross if nodes[edge["target"]]["token_index"] == position
        ),
        "cross_token_edges_any_position": edges_brief(cross),
        "raw_files": {"block_graph": {"path": str(graph_file), "sha256": file_hash(graph_file)}},
        "full_graph_counts": {"nodes": len(nodes), "edges": len(graph["edges"])},
        "projection_evidence": None,
    }
    if projection_dir is None:
        return packet
    projection_dir = Path(projection_dir).resolve()
    manifest = json.loads((projection_dir / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Projection evidence is incomplete")
    for filename in ("parameter_evidence.json", "module_relevance.npz"):
        path = projection_dir / filename
        digest = file_hash(path)
        if digest != manifest["files"][filename]["sha256"]:
            raise ValueError(f"Projection evidence checksum mismatch: {filename}")
        packet["raw_files"][filename] = {"path": str(path), "sha256": digest}
    projections = json.loads((projection_dir / "parameter_evidence.json").read_text())
    pmeta = projections["metadata"]
    for key in ("context_sha256", "target", "contrast", "dtype", "model_config_sha256"):
        if pmeta[key] != metadata[key]:
            raise ValueError(f"Graph/projection mismatch: {key}")
    if not math.isclose(pmeta["score"], metadata["score"], rel_tol=2e-5, abs_tol=2e-5):
        raise ValueError("Graph/projection objective scores differ")

    def ranked_components(kind, field):
        components = []
        for module in projections["modules"]:
            if kind not in module["module"]:
                continue
            for sign in ("positive", "negative"):
                for feature in module[field][sign]:
                    index = feature["index"]
                    width = module.get("head_dim", 1) if field.endswith("heads") else 1
                    components.append(
                        {
                            "parameter": module["parameter"],
                            "layer": module["layer"],
                            "feature_or_head": index,
                            "column_start": index * width,
                            "column_end": (index + 1) * width,
                            "weight_shape": module["weight_shape"],
                            "relevance": feature["relevance"],
                        }
                    )
        return _signed(components, lambda item: item["relevance"], 12)

    packet["projection_evidence"] = {
        "coverage": pmeta["coverage"],
        "formula": pmeta["relevance_formula"],
        "model_weights_sha256": pmeta["model_weights_sha256"],
        "unpatched_forward_max_abs_error": pmeta["unpatched_forward_max_abs_error"],
        "mlp_features_last_position": ranked_components(".mlp.", "last_position_features"),
        "mlp_features_all_positions": ranked_components(".mlp.", "all_positions_features"),
        "attention_heads_last_position": ranked_components(".self_attn.", "last_position_heads"),
        "attention_heads_all_positions": ranked_components(".self_attn.", "all_positions_heads"),
        "mapping": (
            "Zero-based indices. Each component selects all output rows and the given "
            "[column_start, column_end) range. These are input-feature/head relevance, "
            "not individual parameter gradients or proven causal effects."
        ),
    }
    return packet
