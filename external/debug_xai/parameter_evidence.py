"""Export projection-input AttnLRP relevance in an isolated offline process."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import adapter


def signed_top(values: np.ndarray, count: int = 12) -> dict:
    values = np.asarray(values)
    adapter._finite(values, "ranked relevance")
    return {
        "positive": [
            {"index": int(i), "relevance": float(values[i])}
            for i in np.argsort(-values, kind="stable")[:count]
            if values[i] > 0
        ],
        "negative": [
            {"index": int(i), "relevance": float(values[i])}
            for i in np.argsort(values, kind="stable")[:count]
            if values[i] < 0
        ],
    }


def projection_record(name, activation, output, weight_shape, head_dim=None):
    if activation.grad is None or output.grad is None:
        raise RuntimeError(f"No retained modified gradient for {name}.")
    if activation.ndim != 3 or activation.shape[0] != 1:
        raise ValueError(f"Expected a single token sequence for {name}.")
    relevance = (activation.detach() * activation.grad.detach()).float()[0].cpu().numpy()
    output_relevance = (output.detach() * output.grad.detach()).float()[0].cpu().numpy()
    adapter._finite(relevance, f"{name} input relevance")
    adapter._finite(output_relevance, f"{name} output relevance")
    input_sum = relevance.sum(-1, dtype=np.float64)
    output_sum = output_relevance.sum(-1, dtype=np.float64)
    if not np.allclose(input_sum, output_sum, atol=2e-5, rtol=2e-4):
        raise ValueError(f"Bias-free projection relevance is not conserved at {name}.")
    arrays = {
        f"{name}.last_relevance": relevance[-1].copy(),
        f"{name}.sum_relevance": relevance.sum(0, dtype=np.float64),
        f"{name}.absolute_relevance": np.abs(relevance).sum(0, dtype=np.float64),
        f"{name}.token_relevance": input_sum,
    }
    record = {
        "module": name,
        "parameter": f"{name}.weight",
        "layer": int(name.split(".")[2]),
        "weight_shape": list(weight_shape),
        "feature_axis": 1,
        "feature_count": int(relevance.shape[-1]),
        "last_position_total": float(input_sum[-1]),
        "all_positions_total": float(input_sum.sum()),
        "all_positions_absolute": float(np.abs(relevance).sum(dtype=np.float64)),
        "max_projection_conservation_error": float(np.max(np.abs(input_sum - output_sum))),
        "last_position_features": signed_top(arrays[f"{name}.last_relevance"]),
        "all_positions_features": signed_top(arrays[f"{name}.sum_relevance"]),
    }
    if head_dim is not None:
        if relevance.shape[-1] % head_dim:
            raise ValueError(f"Invalid attention-head layout at {name}.")
        heads = relevance.reshape(relevance.shape[0], -1, head_dim).sum(-1, dtype=np.float64)
        arrays[f"{name}.last_head_relevance"] = heads[-1]
        arrays[f"{name}.sum_head_relevance"] = heads.sum(0)
        record.update(
            head_dim=head_dim,
            num_query_heads=heads.shape[-1],
            last_position_heads=signed_top(heads[-1], count=heads.shape[-1]),
            all_positions_heads=signed_top(heads.sum(0), count=heads.shape[-1]),
            head_column_mapping="head h -> weight[:, h * head_dim : (h + 1) * head_dim]",
        )
    return record, arrays


def attribute_parameters(request: adapter.Request, *, output_dir: Path, reference_graph=None):
    if adapter._PATCHED:
        raise RuntimeError("Start a fresh process: the unpatched forward must be checked first.")
    config, tokenizer, input_ids, metadata = adapter.prepare(request)
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(Path(metadata["model_path"]).resolve()):
        raise ValueError("Evidence output must not be inside the base checkpoint directory.")
    output_dir.mkdir(parents=True, exist_ok=False)
    engine = None
    handles = []
    captures = {}
    try:
        torch.set_num_threads(request.threads)
        if request.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")
        config.use_cache = False
        config.return_dict = True
        model, loading = adapter.modeling_qwen3.Qwen3ForCausalLM.from_pretrained(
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
        model.to(torch.device(request.device)).eval().requires_grad_(False)
        model.gradient_checkpointing_disable()
        ids = torch.tensor([input_ids], device=model.device)
        with torch.no_grad():
            ordinary_logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        adapter.patch_qwen3()

        def capture(name):
            def hook(module, inputs, output):
                if name in captures:
                    raise RuntimeError(f"Repeated projection call at {name}.")
                if module.bias is not None:
                    raise ValueError(f"Only bias-free projections are supported: {name}.")
                inputs[0].retain_grad()
                output.retain_grad()
                captures[name] = (inputs[0], output, tuple(module.weight.shape))

            return hook

        for name, module in model.named_modules():
            if name.endswith((".mlp.down_proj", ".self_attn.o_proj")):
                handles.append(module.register_forward_hook(capture(name)))
        engine = adapter.AttributionEngine(
            adapter.LocalManager(model, tokenizer, metadata["model_path"]), batch_chunk_size=1
        )
        topk, logits, _ = engine.compute_logits(
            metadata["context"], topk=min(10, config.vocab_size)
        )
        if engine.input_ids[0].tolist() != input_ids:
            raise RuntimeError("Forward token IDs differ from recorded context IDs.")
        torch.testing.assert_close(logits.float(), ordinary_logits, atol=2e-5, rtol=2e-5)
        forward_error = float((logits.detach().float() - ordinary_logits).abs().max())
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
        input_relevance = engine.compute_input_attribution(backprop)
        adapter._finite(input_relevance, "input relevance")
        if len(captures) != 2 * config.num_hidden_layers:
            raise RuntimeError("Not every MLP/attention projection was captured.")
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("Parameter gradients were unexpectedly allocated.")

        modules, arrays, activations = [], {}, {}
        for name, (value, output, shape) in captures.items():
            head_dim = config.head_dim if name.endswith(".o_proj") else None
            record, module_arrays = projection_record(name, value, output, shape, head_dim)
            if head_dim and record["num_query_heads"] != config.num_attention_heads:
                raise ValueError("Head grouping differs from the Qwen configuration.")
            modules.append(record)
            arrays.update(module_arrays)
            activations[f"{name}.last_input"] = value.detach().float()[0, -1].cpu().numpy()

        reference = None
        if reference_graph is not None:
            reference_graph = Path(reference_graph).resolve()
            graph_metadata = json.loads(reference_graph.read_text())["metadata"]
            for key in ("context_sha256", "target", "contrast", "dtype", "model_config_sha256"):
                if graph_metadata[key] != metadata[key]:
                    raise ValueError(f"Reference graph differs in {key}.")
            if not math.isclose(score, graph_metadata["score"], rel_tol=2e-5, abs_tol=2e-5):
                raise ValueError("Reference graph has a different objective score.")
            reference = {
                "path": str(reference_graph),
                "sha256": adapter._sha256(reference_graph),
                "score": graph_metadata["score"],
            }
        source_weights = sorted(Path(metadata["model_path"]).glob("*.safetensors"))
        if not source_weights:
            raise ValueError("No safetensors source weights found.")
        metadata.update(
            implementation_sha256=adapter._sha256(Path(__file__)),
            adapter_sha256=adapter._sha256(Path(adapter.__file__)),
            model_weights_sha256={p.name: adapter._sha256(p) for p in source_weights},
            score=score,
            target_logit=float(logits[metadata["target"]["id"]].detach()),
            contrast_logit=float(logits[metadata["contrast"]["id"]].detach())
            if metadata["contrast"]
            else None,
            coverage=(
                "All MLP down-projection input features and attention output-projection "
                "input features, at the final context position and summed over all positions. "
                "Head scores group contiguous query-head channels. Not weight gradients, "
                "not a complete generation trace, and not causal intervention effects."
            ),
            relevance_formula="activation * LXT-modified gradient; one contrastive backward",
            sign_semantics="positive supports target relative to contrast; negative opposes it",
            parameter_gradients=False,
            unpatched_forward_max_abs_error=forward_error,
            reference_graph=reference,
        )
        np.savez_compressed(output_dir / "module_relevance.npz", **arrays)
        np.savez_compressed(output_dir / "context_activations.npz", **activations)
        adapter._dump(
            output_dir / "parameter_evidence.json",
            {
                "schema": "debug-xai.projection-relevance.v1",
                "metadata": metadata,
                "modules": modules,
                "input_relevance": input_relevance,
                "top_next_tokens": topk,
                "full_relevance_arrays": "module_relevance.npz",
                "diagnostic_activations": "context_activations.npz",
            },
        )
        manifest = {
            "schema": "debug-xai.projection-relevance-run.v1",
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "score": score,
            "module_count": len(modules),
            "unpatched_forward_max_abs_error": forward_error,
            "files": {
                name: {
                    "sha256": adapter._sha256(output_dir / name),
                    "bytes": (output_dir / name).stat().st_size,
                }
                for name in (
                    "parameter_evidence.json",
                    "module_relevance.npz",
                    "context_activations.npz",
                )
            },
        }
        adapter._dump(output_dir / "manifest.json", manifest)
        return manifest
    except BaseException as exc:
        adapter._dump(
            output_dir / "failure.json", {"error_type": type(exc).__name__, "error": str(exc)}
        )
        raise
    finally:
        for handle in handles:
            handle.remove()
        captures.clear()
        if engine is not None:
            engine.reset()
            engine.input_embeddings = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Existing adapter request.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-graph", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.request.read_text())
    request = adapter.Request(
        model=Path(raw["model_path"]),
        prompt=raw["prompt"],
        error_prefix=raw["error_prefix"],
        target_token=raw["target"]["text"],
        contrast_token=raw["contrast"]["text"] if raw.get("contrast") else None,
        device=raw.get("device", "cpu"),
        dtype=raw.get("dtype", "float32"),
        threads=raw.get("threads", 4),
        max_tokens=raw.get("max_tokens", 512),
    )
    result = attribute_parameters(
        request, output_dir=args.output_dir, reference_graph=args.reference_graph
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
