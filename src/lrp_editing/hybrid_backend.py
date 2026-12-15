"""Editable Transformers state with synchronized, batched vLLM generation."""

import atexit
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import RLock

from .backends import TransformersBackend, split_response
from .evaluation import Generation


class HybridBackend(TransformersBackend):
    def __init__(self, config, generation, *, client=None):
        super().__init__(config, generation)
        self._config = config
        self._lock = RLock()
        self._cached = OrderedDict()
        self._transformers_depth = 0
        self.resident_attributor = None
        if config.shared_lrp:
            from external.debug_xai.resident import ResidentAttributor

            # Capture immutable base hashes before WeightStore or any checkout edits.
            self.resident_attributor = ResidentAttributor(
                self.model, self.tokenizer, config.name_or_path,
                allowed_layers=(12, 13, 14), lock=self._lock,
            )
        # This snapshot is the immutable base that the independent engine loads.
        # Tensor versions also change on temporary original_weights() and rollback.
        self._versions = self._snapshot()
        if client is None:
            from .vllm_client import VllmClient

            client = VllmClient(config.vllm_python, Path(config.vllm_work_dir), {
                "model": config.name_or_path,
                "dtype": config.dtype,
                "seed": generation.seed,
                "max_model_len": config.vllm_max_model_len,
                "gpu_memory_utilization": config.vllm_gpu_memory_utilization,
                "max_num_seqs": config.vllm_max_num_seqs,
            })
        self._client = client
        atexit.register(self.close)

    @contextmanager
    def transformers_session(self):
        """Use authoritative live TF parameters without touching the inference engine."""
        with self._lock:
            self._transformers_depth += 1
            self._cached.clear()
            try:
                yield self
            finally:
                self._transformers_depth -= 1
                self._cached.clear()
                # _versions still describes the last acknowledged vLLM state.

    @contextmanager
    def official_session(self):
        """Temporarily use the official engine, even within an editing TF route."""
        with self._lock:
            previous_depth = self._transformers_depth
            self._transformers_depth = 0
            self._cached.clear()
            try:
                yield self
            finally:
                self._transformers_depth = previous_depth
                self._cached.clear()
                # Preserve _versions: it describes what vLLM actually acknowledged.

    def _generation_provenance(self, backend):
        return {
            "backend": backend,
            "protocol": "shared-tf-lrp/v1" if self._config.shared_lrp else "hybrid-vllm/v1",
            "dtype": self._config.dtype,
            "max_new_tokens": self.generation.max_new_tokens,
            "enable_thinking": self.generation.enable_thinking,
            "seed": self.generation.seed,
            "lrp_patched": backend == "transformers" and self._config.shared_lrp,
        }

    def _snapshot(self):
        return {
            name: (id(p), p.data_ptr(), p._version, tuple(p.shape), str(p.dtype))
            for name, p in self.model.named_parameters()
        }

    def _sync(self):
        current = self._snapshot()
        if set(current) != set(self._versions):
            raise RuntimeError("Live model parameter topology changed")
        changed = [name for name, version in current.items() if version != self._versions[name]]
        if not changed:
            return
        self._cached.clear()
        parameters = dict(self.model.named_parameters())
        tensors = {name: parameters[name].detach().cpu().contiguous().clone() for name in changed}
        self._client.sync_weights(tensors)
        if current != self._snapshot():
            raise RuntimeError("Weights changed during vLLM synchronization")
        self._versions = current

    def _eos(self):
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        return list(eos) if isinstance(eos, (list, tuple)) else [eos]

    def _require_unchanged_generation(self):
        if self._snapshot() != self._versions:
            self._cached.clear()
            raise RuntimeError("Weights changed during vLLM generation")

    def _prompt_ids(self, case):
        ids = tuple(self.tokenizer.encode(self._prompt_text(case), add_special_tokens=False))
        if not ids or len(ids) + self.generation.max_new_tokens > self._config.vllm_max_model_len:
            raise ValueError(f"Case {case.case_id} exceeds vLLM context; no truncation applied")
        return ids

    def _validate_output(self, output, max_new_tokens):
        ids = output["token_ids"]
        if (not isinstance(ids, list) or not ids or len(ids) > max_new_tokens
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("vLLM returned invalid generated token IDs")
        finish = output["finish_reason"]
        if finish not in ("eos", "length"):
            raise ValueError("Unsupported vLLM finish reason")
        if finish == "eos" and ids[-1] not in self._eos():
            raise ValueError("vLLM EOS must be present in actual generated token IDs")
        if finish == "length" and len(ids) != max_new_tokens:
            raise ValueError("vLLM length stop occurred before the configured token limit")
        return tuple(ids), finish

    def prefetch(self, cases):
        with self._lock:
            if self._transformers_depth:
                return
            self._sync()
            keys = list(dict.fromkeys(self._prompt_ids(case) for case in cases))
            missing = [ids for ids in keys if ids not in self._cached]
            if not missing:
                return
            outputs = self._client.generate([list(ids) for ids in missing],
                max_new_tokens=self.generation.max_new_tokens, eos_token_ids=self._eos())
            self._require_unchanged_generation()
            if len(outputs) != len(missing):
                raise ValueError("vLLM returned the wrong number of generations")
            validated = [
                self._validate_output(out, self.generation.max_new_tokens) for out in outputs
            ]
            for key, value in zip(missing, validated, strict=True):
                self._cached[key] = value
            # One complete IFEval split fits; older prompts need not stay resident.
            while len(self._cached) > max(1024, len(keys)):
                self._cached.popitem(last=False)

    def generate(self, cases):
        with self._lock:
            if self._transformers_depth:
                # Enforce the same effective context bound on both generators.
                for case in cases:
                    self._prompt_ids(case)
                return [replace(row, provenance=self._generation_provenance("transformers"))
                        for row in super().generate(cases)]
            self.prefetch(cases)
            result = []
            for case in cases:
                ids, finish = self._cached[self._prompt_ids(case)]
                raw = self.tokenizer.decode(list(ids), skip_special_tokens=True)
                response, reasoning = split_response(raw, self.generation.enable_thinking)
                result.append(Generation(case.case_id, response, raw, len(ids), finish,
                                          reasoning, ids, self._generation_provenance("vllm")))
            self._require_unchanged_generation()
            return result

    def generate_prefixes(self, prefixes, *, max_new_tokens):
        with self._lock:
            if any(not ids or len(ids) + max_new_tokens > self._config.vllm_max_model_len
                   for ids in prefixes):
                raise ValueError("Contrast prefix exceeds vLLM context")
            if not prefixes:
                return []
            if self._transformers_depth:
                return super().generate_prefixes(prefixes, max_new_tokens=max_new_tokens)
            self._sync()
            outputs = self._client.generate(prefixes, max_new_tokens=max_new_tokens,
                                            eos_token_ids=self._eos())
            self._require_unchanged_generation()
            if len(outputs) != len(prefixes):
                raise ValueError("vLLM returned the wrong number of prefix continuations")
            return [list(self._validate_output(out, max_new_tokens)[0]) for out in outputs]

    def reload_weights(self, revision):
        with self._lock:
            self.model.eval()
            self._cached.clear()
            if self._transformers_depth:
                return super().reload_weights(revision)
            if self._config.shared_lrp:
                # Checkouts and cleanup need no worker update. The next actual
                # vLLM generation synchronizes the exact then-current weights.
                return {"revision": revision, "backend": "vllm", "synchronized": False}
            self._sync()
        return {"revision": revision, "backend": "vllm", "synchronized": True}

    def close(self):
        client = getattr(self, "_client", None)
        if client is not None:
            client.close()
