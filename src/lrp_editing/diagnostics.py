import hashlib

import numpy as np
import torch


@torch.inference_mode()
def diagnose_contexts(backend, cases, contexts, modules, layers):
    if not isinstance(contexts, list) or not 1 <= len(contexts) <= 8:
        raise ValueError("Supply 1..8 training contexts")
    if (
        not isinstance(modules, list)
        or len(modules) > 8
        or any(not isinstance(name, str) for name in modules)
        or len(set(modules)) != len(modules)
    ):
        raise ValueError("Supply at most 8 unique projection modules")
    available = dict(backend.model.named_modules())
    selected = {}
    for name in modules:
        if (
            not name.startswith("model.layers.")
            or not name.endswith((".mlp.down_proj", ".self_attn.o_proj"))
            or not isinstance(available.get(name), torch.nn.Linear)
        ):
            raise ValueError(f"Unsupported diagnostic projection: {name}")
        selected[name] = available[name]
    count = backend.model.config.num_hidden_layers + 1
    if (
        not isinstance(layers, list)
        or len(layers) > 8
        or any(type(layer) is not int or not 0 <= layer < count for layer in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("Supply at most 8 unique hidden-state indices")
    prepared = []
    for item in contexts:
        if (
            not isinstance(item, dict)
            or set(item) != {"case_id", "continuation"}
            or item["case_id"] not in cases
            or not isinstance(item["continuation"], str)
            or len(item["continuation"]) > 65536
        ):
            raise ValueError("Each context needs an authorized case_id and continuation text")
        case = cases[item["case_id"]]
        text = backend._prompt_text(case) + item["continuation"]
        inputs = backend.tokenizer(
            text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
        ).to(backend.model.device)
        prompt_ids = backend._encode(case).input_ids[0].tolist()
        ids = inputs.input_ids[0].tolist()
        if ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("Diagnostic continuation must preserve the official prompt tokens")
        limit = min(4096, backend.model.config.max_position_embeddings)
        if not 1 <= len(ids) <= limit:
            raise ValueError(f"Diagnostic context exceeds {limit} tokens; no truncation applied")
        prepared.append((item, text, inputs, len(prompt_ids)))
    tokens = sum(item[2].input_ids.numel() for item in prepared)
    width = sum(m.in_features + m.out_features for m in selected.values())
    width += len(layers) * backend.model.config.hidden_size
    if tokens > 8192 or tokens * width > 32_000_000:
        raise ValueError("Diagnostic batch exceeds 8192 tokens or 32000000 activation elements")

    arrays, summaries = {}, []
    for index, (item, text, inputs, prompt_length) in enumerate(prepared):
        prefix = f"context_{index}"
        handles = []

        def capture(name, array_prefix=prefix):
            def hook(module, args, projection_output):
                for label, value in (("input", args[0]), ("output", projection_output)):
                    array = value[0].float().cpu().numpy()
                    if not np.isfinite(array).all():
                        raise ValueError("Nonfinite diagnostic activations")
                    arrays[f"{array_prefix}/{name}/{label}"] = array.copy()

            return hook

        try:
            for name, module in selected.items():
                handles.append(module.register_forward_hook(capture(name)))
            output = backend.model(**inputs, use_cache=False, output_hidden_states=bool(layers))
            logits = output.logits[0].float()
            ids = inputs.input_ids[0]
            actual = logits[:-1].gather(1, ids[1:, None]).squeeze(1)
            logprobs = actual - torch.logsumexp(logits[:-1], dim=-1)
            arrays[f"{prefix}/token_ids"] = ids.cpu().numpy().copy()
            arrays[f"{prefix}/token_logprobs"] = logprobs.cpu().numpy().copy()
            for layer in layers:
                arrays[f"{prefix}/hidden_{layer}"] = (
                    output.hidden_states[layer][0].float().cpu().numpy().copy()
                )
            top_values, top_ids = logits[-1].topk(min(10, logits.shape[-1]))
            summaries.append(
                {
                    "case_id": item["case_id"],
                    "continuation": item["continuation"],
                    "context_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "tokens": len(ids),
                    "prompt_tokens": prompt_length,
                    "continuation_logprob_start": prompt_length - 1,
                    "array_prefix": prefix,
                    "mean_continuation_logprob": (
                        float(logprobs[prompt_length - 1 :].mean())
                        if len(ids) > prompt_length
                        else None
                    ),
                    "top_next_tokens": [
                        {
                            "id": int(token),
                            "text": backend.tokenizer.decode([int(token)]),
                            "logit": float(value),
                        }
                        for token, value in zip(top_ids, top_values, strict=True)
                    ],
                }
            )
            del output, logits
        finally:
            for handle in handles:
                handle.remove()
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite diagnostic results")
    return {
        "contexts": summaries,
        "modules": modules,
        "layers": layers,
        "hidden_state_semantics": "0=embedding; last index is AFTER final RMSNorm",
        "token_logprob_semantics": "entry i predicts token_ids[i+1] from token_ids[:i+1]",
        "arrays": arrays,
    }
