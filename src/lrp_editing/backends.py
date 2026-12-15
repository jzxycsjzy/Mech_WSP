import hashlib
from pathlib import Path
from typing import Protocol

import torch

from .config import GenerationConfig, ModelConfig
from .data import Case
from .evaluation import Generation


class Backend(Protocol):
    model: torch.nn.Module
    identity: str

    def generate(self, cases: tuple[Case, ...]) -> list[Generation]: ...

    def reload_weights(self, revision: int) -> dict: ...

    def activations(self, case: Case, layers: list[int]) -> dict: ...

    def resolve_tokens(self, texts: list[str]) -> dict: ...

    def probe_context(
        self,
        case: Case,
        baseline_response: str,
        prefix_characters: int,
        modules: list[str],
        token_texts: list[str] | None = None,
        prefix_key: bool = False,
    ) -> dict: ...

    def export(self, path: Path) -> None: ...


def build_backend(config: ModelConfig, generation: GenerationConfig):
    if config.backend == "vllm":
        from .hybrid_backend import HybridBackend

        return HybridBackend(config, generation)
    if config.backend != "transformers":
        raise ValueError(f"Unsupported model backend: {config.backend}")
    return TransformersBackend(config, generation)


def split_response(text: str, thinking: bool) -> tuple[str, str]:
    if not thinking:
        return text, ""
    if "</think>" not in text:
        # An unfinished reasoning trace is not a final answer.
        return "", text
    reasoning, response = text.split("</think>", 1)
    return response.strip("\n"), reasoning.removeprefix("<think>").strip("\n")


class TransformersBackend:
    def __init__(self, config: ModelConfig, generation: GenerationConfig):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.identity = config.name_or_path
        self.generation = generation
        common = {
            "cache_dir": config.cache_dir,
            "local_files_only": config.local_files_only,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(config.name_or_path, **common)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.name_or_path,
            torch_dtype=getattr(torch, config.dtype),
            attn_implementation="eager",
            **common,
        ).to(config.device)
        self.model.eval()
        self.model.requires_grad_(False)
        torch.manual_seed(generation.seed)
        torch.use_deterministic_algorithms(True)

    def _prompt_text(self, case: Case) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": case.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.generation.enable_thinking,
        )

    def _encode(self, case: Case):
        return self.tokenizer(
            self._prompt_text(case),
            return_tensors="pt",
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(self.model.device)

    @torch.inference_mode()
    def generate(self, cases: tuple[Case, ...]) -> list[Generation]:
        from transformers import GenerationConfig as HFGenerationConfig

        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        decoding = HFGenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=self.generation.max_new_tokens,
            eos_token_id=eos,
            pad_token_id=pad,
            bos_token_id=self.tokenizer.bos_token_id,
            use_cache=True,
        )
        generations = []
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        for case in cases:
            inputs = self._encode(case)
            length = inputs.input_ids.shape[1]
            context_limit = getattr(self.model.config, "max_position_embeddings", None)
            if context_limit and length + self.generation.max_new_tokens > context_limit:
                raise ValueError(
                    f"Case {case.case_id} exceeds context window; no truncation applied"
                )
            output = self.model.generate(
                **inputs, generation_config=decoding, use_model_defaults=False, do_sample=False
            )[0, length:]
            raw = self.tokenizer.decode(output, skip_special_tokens=True)
            response, reasoning = split_response(raw, self.generation.enable_thinking)
            finish = "eos" if output.numel() and output[-1].item() in eos_ids else "length"
            generations.append(
                Generation(
                    case.case_id,
                    response,
                    raw,
                    output.numel(),
                    finish,
                    reasoning,
                    tuple(output.tolist()),
                )
            )
        return generations

    def reload_weights(self, revision: int) -> dict:
        # Edits target the same Parameter objects used by generate; no KV cache survives a call.
        self.model.eval()
        return {"revision": revision, "backend": "transformers", "in_place": True}

    @torch.inference_mode()
    def generate_prefixes(self, prefixes, *, max_new_tokens):
        from transformers import GenerationConfig as HFGenerationConfig

        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        decoding = HFGenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                      max_new_tokens=max_new_tokens,
                                      eos_token_id=eos, pad_token_id=pad)
        results = []
        for prefix in prefixes:
            output = self.model.generate(
                input_ids=torch.tensor([prefix], device=self.model.device),
                generation_config=decoding, use_model_defaults=False, do_sample=False,
            )[0, len(prefix):]
            results.append(output.tolist())
        return results

    def close(self):
        pass

    def resolve_tokens(self, texts: list[str]) -> dict:
        if not isinstance(texts, list) or not 1 <= len(texts) <= 32:
            raise ValueError("Supply 1..32 token texts")
        if any(not isinstance(text, str) or not 1 <= len(text) <= 256 for text in texts):
            raise ValueError("Token texts must contain 1..256 characters")
        results = []
        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            results.append(
                {
                    "text": text,
                    "token_ids": ids,
                    "pieces": [self.tokenizer.decode([i]) for i in ids],
                    "roundtrip": self.tokenizer.decode(ids),
                    "single_token": len(ids) == 1,
                }
            )
        return {"tokens": results}

    @torch.inference_mode()
    def activations(self, case: Case, layers: list[int]) -> dict:
        count = self.model.config.num_hidden_layers + 1
        if not layers or len(set(layers)) != len(layers):
            raise ValueError("Supply unique hidden-state layer indices")
        if any(type(layer) is not int or not 0 <= layer < count for layer in layers):
            raise ValueError(f"Hidden-state layer indices must be between 0 and {count - 1}")
        if len(layers) * self.model.config.hidden_size > 16384:
            raise ValueError("Activation response exceeds 16384 elements")
        inputs = self._encode(case)
        if inputs.input_ids.shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("Case exceeds context window; no truncation applied")
        output = self.model(**inputs, output_hidden_states=True, use_cache=False)
        return {
            "case_id": case.case_id,
            "position": "last_prompt_token",
            "token_id": inputs.input_ids[0, -1].item(),
            "hidden_states": {
                str(layer): output.hidden_states[layer][0, -1].float().cpu().tolist()
                for layer in layers
            },
        }

    @torch.inference_mode()
    def probe_context(
        self,
        case: Case,
        baseline_response: str,
        prefix_characters: int,
        modules: list[str],
        token_texts: list[str] | None = None,
        prefix_key: bool = False,
    ) -> dict:
        if type(prefix_characters) is not int or not 0 <= prefix_characters <= len(
            baseline_response
        ):
            raise ValueError("prefix_characters must select a prefix of the original response")
        if not isinstance(modules, list) or not 1 <= len(modules) <= 4:
            raise ValueError("Supply 1..4 projection module names")
        if any(not isinstance(name, str) for name in modules) or len(set(modules)) != len(modules):
            raise ValueError("Projection module names must be unique strings")
        available = dict(self.model.named_modules())
        selected = {}
        for name in modules:
            if (
                not name.startswith("model.layers.")
                or not name.endswith((".mlp.down_proj", ".self_attn.o_proj"))
                or name not in available
                or not isinstance(available[name], torch.nn.Linear)
            ):
                raise ValueError(f"Not a supported internal projection: {name}")
            selected[name] = available[name]
        positions = 2 if prefix_characters else 1
        if type(prefix_key) is not bool:
            raise ValueError("prefix_key must be a boolean")
        elements = sum(
            positions * (module.in_features + module.out_features)
            + (module.in_features if prefix_key else 0)
            for module in selected.values()
        )
        if elements > 16384:
            raise ValueError("Activation response exceeds 16384 elements")
        if token_texts is None:
            token_texts = []
        if not isinstance(token_texts, list) or len(token_texts) > 16:
            raise ValueError("Supply at most 16 token texts")
        tokens = self.resolve_tokens(token_texts)["tokens"] if token_texts else []
        if any(
            not token["single_token"] or token["roundtrip"] != token["text"] for token in tokens
        ):
            raise ValueError("Each requested token must round-trip as exactly one token")
        prompt = self._prompt_text(case)
        prefix = baseline_response[:prefix_characters]
        text = prompt + prefix
        inputs = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
        ).to(self.model.device)
        ids = inputs.input_ids[0].tolist()
        prompt_ids = self._encode(case).input_ids[0].tolist()
        if ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("Prefix tokenization must preserve the unchanged chat prompt")
        prompt_position = len(prompt_ids) - 1
        limit = min(512, self.model.config.max_position_embeddings)
        if not 0 < len(ids) <= limit:
            raise ValueError(f"Probe context must contain 1..{limit} tokens; no truncation applied")
        if prefix_characters:
            if not self.tokenizer.is_fast:
                raise ValueError("A fast tokenizer is required for baseline-prefix boundaries")
            full = self.tokenizer(
                prompt + baseline_response, add_special_tokens=False, return_offsets_mapping=True
            )
            boundary = len(text)
            if (
                boundary not in {end for _, end in full["offset_mapping"]}
                or ids != full["input_ids"][: len(ids)]
            ):
                raise ValueError("Prefix must end at a token boundary of the original response")

        captured, handles = {}, []

        def capture(name):
            def hook(module, args, output):
                values = (args[0][0, -1].float(), output[0, -1].float())
                if not all(torch.isfinite(value).all() for value in values):
                    raise ValueError("Nonfinite projection activations")
                captured[name] = {
                    "parameter": f"{name}.weight",
                    "weight_shape": list(module.weight.shape),
                    "input": values[0].cpu().tolist(),
                    "output": values[1].cpu().tolist(),
                    "prompt_anchor": None,
                }
                if prefix_key:
                    matrix = args[0][0].float().cpu().double()
                    target = matrix[-1]
                    _, singular, basis = torch.linalg.svd(matrix[:-1], full_matrices=False)
                    tolerance = float(singular.max()) * 1e-8 if singular.numel() else 0.0
                    basis = basis[singular > tolerance]
                    residual = target - basis.T @ (basis @ target)
                    relative = float(residual.norm() / target.norm().clamp_min(1e-30))
                    denominator = float(residual @ target)
                    key = None
                    if relative >= 1e-6 and denominator > 0:
                        key = (residual / denominator).float().double()
                        if not torch.isfinite(key).all():
                            key = None
                    captured[name]["prefix_preserving_key"] = {
                        "vector": key.tolist() if key is not None else None,
                        "prior_positions": matrix.shape[0] - 1,
                        "prior_rank": basis.shape[0],
                        "relative_residual": relative,
                        "key_norm": float(key.norm()) if key is not None else None,
                        "target_dot": float(key @ target) if key is not None else None,
                        "max_prior_dot": float((matrix[:-1] @ key).abs().max())
                        if key is not None and matrix.shape[0] > 1
                        else 0.0,
                        "definition": (
                            "Final input projected off the span of all earlier projection inputs, "
                            "then scaled to dot(final_input, key)=1; rounded to float32. "
                            "No target labels, gradients or weight fitting. A rank-one update "
                            "using this right vector approximately preserves earlier positions "
                            "of this fixed context; inspect conditioning and test full generation."
                        ),
                    }
                if prefix_characters:
                    anchor = (
                        args[0][0, prompt_position].float(),
                        output[0, prompt_position].float(),
                    )
                    if not all(torch.isfinite(value).all() for value in anchor):
                        raise ValueError("Nonfinite prompt-anchor activations")
                    captured[name]["prompt_anchor"] = {
                        "input": anchor[0].cpu().tolist(),
                        "output": anchor[1].cpu().tolist(),
                    }

            return hook

        try:
            for name, module in selected.items():
                handles.append(module.register_forward_hook(capture(name)))
            logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite probe logits")
            if set(captured) != set(selected):
                raise ValueError("Some requested projections were not executed")
        finally:
            for handle in handles:
                handle.remove()
        values, indices = logits.topk(min(10, logits.numel()))
        return {
            "case_id": case.case_id,
            "prefix_characters": prefix_characters,
            "prefix_text": prefix,
            "context_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "input_token_ids": ids,
            "logit_position": len(ids) - 1,
            "prompt_anchor_position": prompt_position,
            "position_semantics": "Last token of fixed prompt plus original-response prefix",
            "modules": captured,
            "token_logits": [
                {
                    "text": token["text"],
                    "id": token["token_ids"][0],
                    "logit": float(logits[token["token_ids"][0]]),
                }
                for token in tokens
            ],
            "top_next_tokens": [
                {
                    "id": int(index),
                    "text": self.tokenizer.decode([int(index)]),
                    "logit": float(value),
                }
                for value, index in zip(values, indices, strict=True)
            ],
        }

    def export(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)

    def diagnose_contexts(self, cases, contexts, modules, layers):
        from .diagnostics import diagnose_contexts

        return diagnose_contexts(self, cases, contexts, modules, layers)
