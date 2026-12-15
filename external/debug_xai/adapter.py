"""New offline loading/export glue around the frozen Debug-XAI attribution engine."""

# ruff: noqa: E402 -- validate and prepend the extracted packages before importing them

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
for _name in ("lxt", "backend_insider"):
    for _module_name, _module in list(sys.modules.items()):
        if _module_name == _name or _module_name.startswith(_name + "."):
            _origin = getattr(_module, "__file__", None)
            if _origin is None or not Path(_origin).resolve().is_relative_to(UPSTREAM):
                raise RuntimeError(
                    f"{_module_name} was already imported from another tree. "
                    "Use the standalone CLI."
                )
sys.path.insert(0, str(UPSTREAM))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
import transformers
from backend_insider.core import AttributionEngine
from backend_insider.models.qwen import QwenDecomposer
from lxt.efficient import monkey_patch
from lxt.efficient.models.qwen3 import attnLRP
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

from .graph_storage import expected_transitions, selected_transitions, transition_coverage
from .graph_storage import write_dense_graph as _write_dense_graph
from .lazy_graph import validate_replay_identity, write_reconstruction_recipe
from .memory_policy import ATTENTION_MATRIX_BUDGET_BYTES, connection_chunk_size

_PATCHED = False


@dataclass(frozen=True)
class Request:
    model: Path
    prompt: str
    target_token: str
    error_prefix: str = ""
    contrast_token: str | None = None
    device: str = "cpu"
    dtype: str = "float32"
    granularity: str = "block"
    chunk_size: int = 1
    threads: int = 1
    max_tokens: int = 512
    target_token_id: int | None = None
    contrast_token_id: int | None = None
    exact_input_ids: tuple[int, ...] | None = None
    parent_manifest: Path | None = None
    blob_root: Path | None = None
    candidate_id: str | None = None
    graph_format: str = "json"
    transition_layers: tuple[int, ...] | None = None
    expected_identity: dict[str, Any] | None = None


def check_imports() -> dict[str, Any]:
    return {
        "status": "imports_ok",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "engine": str(UPSTREAM / "backend_insider/core.py"),
        "lxt": str(UPSTREAM / "lxt"),
        "weights_loaded": False,
        "cuda_initialized": torch.cuda.is_initialized(),
    }


def patch_qwen3() -> None:
    global _PATCHED
    if _PATCHED:
        return
    if modeling_qwen3.eager_attention_forward.__module__ != modeling_qwen3.__name__:
        raise RuntimeError("Qwen3 attention is already patched. Start a fresh subprocess.")
    monkey_patch(modeling_qwen3, patch_map=attnLRP)
    _PATCHED = True


class CausalQwenDecomposer(QwenDecomposer):
    """The original reconstruction omitted the mask supplied by Qwen3Model."""

    def forward_part1(
        self, layer_module, hidden_states, position_embeddings=None, attention_mask=None
    ):
        if attention_mask is None:
            length = hidden_states.shape[1]
            attention_mask = torch.full(
                (length, length),
                torch.finfo(hidden_states.dtype).min,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ).triu(1)[None, None, :, :]
        return super().forward_part1(
            layer_module, hidden_states, position_embeddings, attention_mask
        )


class LocalManager:
    def __init__(self, model, tokenizer, model_path: str):
        self.model = model
        self.tokenizer = tokenizer
        self.decomposer = CausalQwenDecomposer()
        self.current_lrp_rule = "Attn-LRP"
        self.current_model_path = model_path

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer


def resolve_token(tokenizer, text: str, *, name: str) -> dict[str, Any]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"{name} must encode to exactly one token, got {ids} for {text!r}; "
            "no first-token fallback."
        )
    token_id = int(ids[0])
    decoded = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
    if decoded != text:
        raise ValueError(
            f"{name} does not round-trip exactly: {text!r} -> {decoded!r}. Use decoded token text."
        )
    return {
        "text": text,
        "id": token_id,
        "vocabulary_piece": tokenizer.convert_ids_to_tokens(token_id),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dump(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def stage_layout(n_layers: int, granularity: str) -> list[dict[str, Any]]:
    stages = [{"layer": -1, "site": "embedding", "id": "embedding"}]
    for layer in range(n_layers):
        if granularity == "subblock":
            stages.append({"layer": layer, "site": "mid", "id": f"L{layer}.mid"})
        stages.append({"layer": layer, "site": "post", "id": f"L{layer}.post"})
    return stages


def _engine_stage(stage: dict[str, Any]):
    return (stage["layer"], "mid") if stage["site"] == "mid" else stage["layer"]


def _finite(values: Any, label: str) -> None:
    if not np.isfinite(np.asarray(values)).all():
        raise ValueError(
            f"Nonfinite {label}; this run is invalid, not usable attribution evidence."
        )


def snapshot_nodes(
    engine: AttributionEngine, stages: list[dict[str, Any]], tokens: list[dict[str, Any]]
):
    nodes = []
    for stage in stages:
        if stage["layer"] == -1:
            activation = engine.input_embeddings
        else:
            layer = engine.manager.model.model.layers[stage["layer"]]
            activation = (
                layer.post_attention_layernorm.mid_activation
                if stage["site"] == "mid"
                else layer.output
            )
        if activation.grad is None:
            raise RuntimeError(f"No retained gradient for {stage['id']}.")
        relevance = (
            (activation.detach() * activation.grad.detach()).float().sum(-1)[0].cpu().tolist()
        )
        _finite(relevance, f"{stage['id']} node relevance")
        for index, value in enumerate(relevance):
            nodes.append(
                {
                    "id": f"{stage['id']}:{index}",
                    "layer": stage["layer"],
                    "site": stage["site"],
                    "token_index": index,
                    "token_id": tokens[index]["token_id"],
                    "token_text": tokens[index]["text"],
                    "relevance": value,
                }
            )
    return nodes


def connection_matrices(engine: AttributionEngine, stages: list[dict[str, Any]], length: int,
                        transition_layers=None):
    # The caller has already removed hooks after one full-model forward/backward.
    # Each reconstruction independently reads the original source activation and
    # original full-LRP target.grad; skipped matrices are never prerequisites.
    for source, target in selected_transitions(stages, transition_layers):
        result = None
        for item in engine.compute_connection_matrix_gen(
            _engine_stage(source), _engine_stage(target), node_threshold=0.0
        ):
            if item["type"] == "result":
                result = item["payload"]
        if result is None or result["matrix"].shape != (length, length):
            raise RuntimeError(f"Incomplete connection matrix: {source['id']} -> {target['id']}")
        for key in ("matrix", "real_source_rel", "real_target_rel"):
            _finite(result[key], f"{source['id']} -> {target['id']} {key}")
        yield source["id"], target["id"], result["matrix"]


def write_graph(
    path: Path, metadata: dict[str, Any], nodes: list[dict[str, Any]], matrices: Iterable
):
    """Stream every matrix cell, including exact zeros, without a NetworkX copy."""
    length = metadata["num_tokens"]
    expected_pairs = expected_transitions(metadata)
    transition_total = len(expected_pairs)
    edge_count = nonzero_count = transition_count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(
            '{"schema":"debug-xai.residual-token-graph.v1","directed":true,"multigraph":false,"metadata":'
        )
        json.dump(metadata, stream, ensure_ascii=False, allow_nan=False)
        stream.write(',"nodes":')
        json.dump(nodes, stream, ensure_ascii=False, allow_nan=False)
        stream.write(',"edges":[\n')
        first = True
        for source, target, matrix in matrices:
            if transition_count >= transition_total or (source, target) != expected_pairs[transition_count]:
                raise ValueError("Unexpected or duplicate graph transition.")
            if len(matrix) != length or any(len(row) != length for row in matrix):
                raise ValueError("Connection matrix shape does not match the token layout.")
            for row, values in enumerate(matrix):
                entries = []
                for column, value in enumerate(values):
                    weight = float(value)
                    if not math.isfinite(weight):
                        raise ValueError("Nonfinite edge weight.")
                    entries.append(
                        {
                            "source": f"{source}:{column}",
                            "target": f"{target}:{row}",
                            "weight": weight,
                        }
                    )
                    nonzero_count += int(weight != 0.0)
                if not first:
                    stream.write(",\n")
                stream.write(
                    ",".join(
                        json.dumps(edge, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                        for edge in entries
                    )
                )
                first = False
                edge_count += len(entries)
            transition_count += 1
        if transition_count != transition_total:
            raise ValueError("Missing or extra graph transitions.")
        expected_nodes = len(metadata["stages"]) * length
        if len(nodes) != expected_nodes or edge_count != transition_total * length * length:
            raise ValueError("Graph coverage is incomplete.")
        statistics = {
            "nodes": len(nodes),
            "edges": edge_count,
            "nonzero_edges": nonzero_count,
            "zero_edges": edge_count - nonzero_count,
            "transitions": transition_count,
        }
        stream.write('],"statistics":')
        json.dump(statistics, stream)
        stream.write("}\n")
    return statistics


def write_dense_graph(path, metadata, nodes, matrices):
    return _write_dense_graph(path, metadata, nodes, matrices)


def prepare(request: Request, *, config=None, tokenizer=None):
    if transformers.__version__ not in {"4.57.3", "4.57.6"}:
        raise ValueError(
            "This extracted adapter is validated for Transformers 4.57.3/4.57.6, "
            "not other versions."
        )
    if request.dtype not in {"float32", "bfloat16", "float16"}:
        raise ValueError("Unsupported dtype.")
    if (
        request.granularity not in {"block", "subblock"}
        or min(request.chunk_size, request.threads, request.max_tokens) < 1
    ):
        raise ValueError("Invalid graph or resource configuration.")
    device = torch.device(request.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only cpu and cuda devices are supported.")
    model_path = request.model.resolve()
    if not model_path.is_dir():
        raise ValueError(f"--model must be an existing local directory: {model_path}")
    if config is None:
        config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if config.model_type != "qwen3":
        raise ValueError(f"Only dense Qwen3 is supported, not {config.model_type!r}.")
    if getattr(config, "quantization_config", None):
        raise ValueError("Quantized checkpoints are not supported by this minimal extraction.")
    if getattr(config, "use_sliding_window", False) or any(
        kind != "full_attention" for kind in (getattr(config, "layer_types", None) or [])
    ):
        raise ValueError(
            "Sliding-window or hybrid attention is not covered by the causal reconstruction."
        )
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, use_fast=True
        )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for exact token/character coordinates.")

    def objective_token(text, token_id, name):
        if token_id is None:
            return resolve_token(tokenizer, text, name=name)
        if type(token_id) is not int or not 0 <= token_id < config.vocab_size:
            raise ValueError("Invalid explicit objective token ID")
        return {
            "id": token_id,
            "text": tokenizer.decode([token_id]),
            "vocabulary_piece": tokenizer.convert_ids_to_tokens(token_id),
            "selection": "exact generated/candidate token ID",
        }

    target = objective_token(request.target_token, request.target_token_id, "target")
    contrast = (
        objective_token(request.contrast_token, request.contrast_token_id, "contrast")
        if request.contrast_token is not None or request.contrast_token_id is not None
        else None
    )
    if contrast is not None and target["id"] == contrast["id"]:
        raise ValueError("Target and contrast resolve to the same token.")
    for candidate in (target, contrast):
        if candidate is not None and not 0 <= candidate["id"] < config.vocab_size:
            raise ValueError("Candidate token is outside the model vocabulary.")
    context = request.prompt + request.error_prefix
    encoded = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    if request.exact_input_ids is not None:
        exact = list(request.exact_input_ids)
        if any(type(token) is not int or not 0 <= token < config.vocab_size for token in exact):
            raise ValueError("Invalid exact context token IDs")
        if tokenizer.decode(exact, clean_up_tokenization_spaces=False) != context:
            raise ValueError("Exact token IDs do not decode to the recorded context")
        if exact != input_ids:
            # Byte-fragment and BPE boundary offsets cannot be inferred by retokenization.
            encoded["offset_mapping"] = [(None, None)] * len(exact)
        input_ids = exact
    limit = min(request.max_tokens, config.max_position_embeddings)
    if not 0 < len(input_ids) <= limit:
        raise ValueError(
            f"Context has {len(input_ids)} tokens; allowed range is 1..{limit}. "
            "No truncation was applied."
        )
    boundary = len(request.prompt)
    tokens = []
    for index, (token_id, (start, end)) in enumerate(
        zip(input_ids, encoded["offset_mapping"], strict=True)
    ):
        segment = (
            "exact_token_ids"
            if start is None
            else "prompt"
            if end <= boundary
            else "error_prefix"
            if start >= boundary
            else "boundary_overlap"
        )
        tokens.append(
            {
                "index": index,
                "token_id": token_id,
                "text": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
                "vocabulary_piece": tokenizer.convert_ids_to_tokens(token_id),
                "char_start": start,
                "char_end": end,
                "context_slice": context[start:end] if start is not None else None,
                "segment": segment,
            }
        )
    stages = stage_layout(config.num_hidden_layers, request.granularity)
    coverage = transition_coverage(stages, request.transition_layers, len(input_ids))
    effective_chunk = connection_chunk_size(
        request.chunk_size, len(input_ids), config.num_attention_heads,
        4 if request.dtype == "float32" else 2,
    )
    metadata = {
        "model_path": str(model_path),
        "model_type": config.model_type,
        "model_config_sha256": _sha256(model_path / "config.json"),
        "model_weights_sha256": None,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "implementation_sha256": _sha256(Path(__file__)),
        "source_manifest_sha256": _sha256(ROOT / "source_manifest.json")
        if (ROOT / "source_manifest.json").exists()
        else None,
        "tokenizer_file_sha256": {
            name: _sha256(model_path / name)
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
            if (model_path / name).is_file()
        },
        "prompt": request.prompt,
        "error_prefix": request.error_prefix,
        "context": context,
        "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "chat_template_applied": False,
        "add_special_tokens": False,
        "num_tokens": len(input_ids),
        "tokens": tokens,
        "target": target,
        "contrast": contrast,
        "objective": "target_logit_minus_contrast_logit" if contrast else "target_logit",
        "logit_position": len(input_ids) - 1,
        "predicted_token_position": len(input_ids),
        "lrp_rule": "Attn-LRP",
        "device": str(device),
        "dtype": request.dtype,
        "attention_implementation": "eager",
        "gradient_checkpointing": False,
        "training": False,
        "use_cache": False,
        "chunk_size": effective_chunk,
        "requested_chunk_size": request.chunk_size,
        "connection_chunk_sizes": {
            item["target"]: effective_chunk for item in coverage["computed_transitions"]
        },
        "attention_matrix_budget_bytes": ATTENTION_MATRIX_BUDGET_BYTES,
        "backward_retain_graph": False,
        "threads": request.threads,
        "max_tokens": request.max_tokens,
        "granularity": request.granularity,
        "stages": stages,
        "transition_coverage": coverage,
        "coverage": (
            "All tokens at embeddings and all decoder-block residual stages; "
            "hidden dimensions summed. No explicit final-norm/lm-head/"
            "attention-head/neuron/parameter nodes."
        ),
        "pruning": {
            "node_threshold": 0.0,
            "edge_threshold": 0.0,
            "edge_comparison": "include every matrix cell, including exact zero",
            "top_p": None,
            "connected_component_filter": False,
            "layer_subset": None,
        },
        "matrix_orientation": (
            "matrix[target_token_index, source_token_index]; edges source -> target"
        ),
        "expected_nodes": len(stages) * len(input_ids),
        "expected_edges": coverage["expected_stored_edges"],
        "exact_input_ids": input_ids,
        "token_ids_authoritative": request.exact_input_ids is not None,
    }
    if request.graph_format not in ("json", "dense_npz"):
        raise ValueError("Unknown complete graph storage format")
    return config, tokenizer, input_ids, metadata


def attribute(request: Request, *, output_dir: Path | None, dry_run: bool = False):
    """Legacy isolated entry point, including a fresh checkpoint load."""
    return _attribute(request, output_dir=output_dir, dry_run=dry_run)


def _attribute(request: Request, *, output_dir: Path | None, dry_run: bool = False,
               model=None, tokenizer=None, current_parent=None, model_weights_sha256=None):
    """Export one request; resident callers own and verify the supplied model state."""
    supplied_model = model is not None
    config, tokenizer, input_ids, metadata = prepare(
        request, config=model.config if supplied_model else None, tokenizer=tokenizer,
    )
    if dry_run:
        return {"status": "preflight_only", "weights_loaded": False, **metadata}
    if output_dir is None:
        raise ValueError("output_dir is required.")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    engine = None
    try:
        parent_manifest = request.parent_manifest
        if request.transition_layers is not None and parent_manifest is not None:
            # Snapshot before loading overlays: later scratch-manifest changes cannot
            # alter the candidate used by a lazy request.
            parent_manifest = output_dir / "candidate.json"
            parent_manifest.write_bytes(request.parent_manifest.read_bytes())
        _dump(output_dir / "request.json", metadata)
        torch.set_num_threads(request.threads)
        if torch.device(request.device).type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was explicitly requested but is unavailable.")
        patch_qwen3()
        config.use_cache = False
        config.return_dict = True
        if supplied_model:
            if current_parent is None or model_weights_sha256 is None:
                raise ValueError("Resident attribution requires verified model and candidate identities")
            # Validate the immutable snapshot, not an earlier read of the mutable path.
            components = json.loads(parent_manifest.read_text())
            canonical = json.dumps(components, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            snapshot_id = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
            if snapshot_id != request.candidate_id or snapshot_id != current_parent["candidate_id"]:
                raise ValueError("Resident attribution candidate changed before export")
            loading = {}
            metadata["current_parent"] = dict(current_parent)
            metadata["model_weights_sha256"] = dict(model_weights_sha256)
            metadata["model_residency"] = "shared_transformers"
        else:
            model, loading = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(
                metadata["model_path"],
                config=config,
                torch_dtype=getattr(torch, request.dtype),
                attn_implementation="eager",
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                output_loading_info=True,
            )
            if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError(f"Checkpoint was not loaded exactly: {loading}")
            if request.parent_manifest is not None:
                from .current_weights import apply_parent

                if request.blob_root is None or request.candidate_id is None:
                    raise ValueError("Parent attribution requires blobs and exact candidate identity")
                metadata["current_parent"] = apply_parent(
                    model, parent_manifest, request.blob_root, request.candidate_id
                )
            metadata["model_weights_sha256"] = {
                path.name: _sha256(path) for path in sorted(request.model.glob("*.safetensors"))
            }
            model.to(torch.device(request.device))
        model.eval()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        manager = LocalManager(model, tokenizer, metadata["model_path"])
        engine = AttributionEngine(manager, batch_chunk_size=metadata["chunk_size"])
        topk, logits, _ = engine.compute_logits(
            metadata["context"],
            topk=min(10, config.vocab_size),
            capture_mid=request.granularity == "subblock",
            exact_input_ids=input_ids,
        )
        if engine.input_ids[0].tolist() != input_ids:
            raise RuntimeError("Forward-pass token IDs differ from recorded context IDs.")
        _finite(logits.detach().float().cpu().numpy(), "next-token logits")
        backprop = {
            "lrp_rule": "Attn-LRP",
            "mode": "max_logit",
            "target_token_id": metadata["target"]["id"],
        }
        if metadata["contrast"]:
            backprop.update(
                mode="logit_diff", strategy="by_ref_token", ref_token_id=metadata["contrast"]["id"]
            )
        score = float(engine.get_target_score(backprop).detach())
        if not math.isfinite(score):
            raise ValueError("Nonfinite target score.")
        relevance = engine.compute_input_attribution(backprop, retain_graph=False)
        _finite(relevance, "input relevance")
        nodes = snapshot_nodes(engine, metadata["stages"], metadata["tokens"])
        # One backward only; reconstruction must not overwrite the retained activations.
        engine.remove_hooks()
        metadata["score"] = score
        metadata["weights_loaded"] = True
        metadata["actual_dtype"] = str(model.dtype)
        metadata["actual_device"] = str(model.device)
        metadata["target_logit"] = float(logits[metadata["target"]["id"]].detach())
        metadata["contrast_logit"] = (
            float(logits[metadata["contrast"]["id"]].detach()) if metadata["contrast"] else None
        )
        metadata["backprop_config"] = backprop
        if request.expected_identity is not None:
            validate_replay_identity(metadata, request.expected_identity)
        if request.transition_layers is not None and parent_manifest is not None:
            replay_request = {
                **asdict(request), "parent_manifest": str(parent_manifest),
                "model": str(request.model.resolve()), "blob_root": str(request.blob_root.resolve()),
                "exact_input_ids": input_ids, "target_token_id": metadata["target"]["id"],
                "contrast_token_id": (metadata["contrast"] or {}).get("id"),
            }
            write_reconstruction_recipe(output_dir, replay_request, metadata, sys.executable)
        _dump(
            output_dir / "input_attribution.json",
            {
                "schema": "debug-xai.input-attribution.v1",
                "metadata": metadata,
                "tokens": [
                    {**token, "relevance": value}
                    for token, value in zip(metadata["tokens"], relevance, strict=True)
                ],
                "relevance": relevance,
                "relevance_sum": sum(relevance),
                "top_next_tokens": topk,
            },
        )
        partial_graph = output_dir / "attribution_graph.partial.json"
        writer = write_dense_graph if request.graph_format == "dense_npz" else write_graph
        statistics = writer(
            partial_graph,
            metadata,
            nodes,
            connection_matrices(engine, metadata["stages"], len(input_ids), request.transition_layers),
        )
        partial_graph.rename(output_dir / "attribution_graph.json")
        _dump(output_dir / "request.json", metadata)
        manifest = {
            "schema": "debug-xai.run.v1",
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "objective": metadata["objective"],
            "score": score,
            "graph": statistics,
            "pruning": metadata["pruning"],
            "finite_values": True,
            "unexpected_checkpoint_keys": loading.get("unexpected_keys", []),
            "files": {
                name: {
                    "sha256": _sha256(output_dir / name),
                    "bytes": (output_dir / name).stat().st_size,
                }
                for name in (
                    "request.json",
                    "input_attribution.json",
                    "attribution_graph.json",
                    *(name for name in ("candidate.json", "reconstruction.json")
                      if (output_dir / name).exists()),
                    *(path.name for path in sorted(output_dir.glob("transition_*.npz"))),
                )
            },
        }
        _dump(output_dir / "manifest.json", manifest)
        return manifest
    except BaseException as exc:
        _dump(
            output_dir / "failure.json",
            {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise
    finally:
        if engine is not None:
            engine.reset()
            engine.input_embeddings = None
