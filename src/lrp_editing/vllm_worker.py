"""FP32 Qwen generation and verified in-place weight updates in vLLM 0.11.2."""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import socket
import traceback
from pathlib import Path

from .vllm_client import APPROVED_ROOT, file_sha256, receive_message, send_message


def parameter_view(model, hf_name: str):
    """Resolve a TP=1 HF parameter to its exact slice in vLLM's packed weights."""
    prefix, leaf = hf_name.rsplit(".", 1)
    parent_name, _, projection = prefix.rpartition(".")
    parent = model.get_submodule(parent_name)
    if projection in {"q_proj", "k_proj", "v_proj"}:
        packed_name = f"{parent_name}.qkv_proj.{leaf}"
        q_size, kv_size = parent.q_size, parent.kv_size
        offset, size = {"q_proj": (0, q_size), "k_proj": (q_size, kv_size),
                        "v_proj": (q_size + kv_size, kv_size)}[projection]
        return packed_name, model.get_parameter(packed_name).narrow(0, offset, size)
    if projection in {"gate_proj", "up_proj"}:
        packed_name = f"{parent_name}.gate_up_proj.{leaf}"
        packed = model.get_parameter(packed_name)
        if packed.shape[0] % 2:
            raise ValueError(f"Invalid gate/up packed shape for {hf_name}")
        size = packed.shape[0] // 2
        return packed_name, packed.narrow(0, 0 if projection == "gate_proj" else size, size)
    return hf_name, model.get_parameter(hf_name)


def apply_weight_file(engine, path: Path, expected_sha256: str, work_dir: Path) -> dict:
    import torch
    from safetensors.torch import load_file

    path = Path(path).resolve()
    if not path.is_relative_to(Path(work_dir).resolve()) or path.suffix != ".safetensors":
        raise ValueError("Weight update path must be a safetensors file under work_dir")
    if file_sha256(path) != expected_sha256:
        raise ValueError("Weight update checksum mismatch")
    weights = load_file(str(path), device="cpu")
    if not weights:
        raise ValueError("Weight update is empty")

    def apply(model):
        expected_names = set()
        for name, value in weights.items():
            packed_name, destination = parameter_view(model, name)
            if value.dtype != torch.float32 or destination.dtype != torch.float32:
                raise ValueError(f"FP32 required for synchronized weight {name}")
            if destination.shape != value.shape:
                raise ValueError(f"Shape mismatch for synchronized weight {name}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite synchronized weight {name}")
            expected_names.add(packed_name)
        with torch.inference_mode():
            loaded = model.load_weights(iter(weights.items()))
        if loaded is None or set(loaded) != expected_names:
            raise RuntimeError(
                f"Weight verification failed: loaded={loaded}, expected={expected_names}"
            )
        for name, value in weights.items():
            _, destination = parameter_view(model, name)
            if not torch.equal(destination.detach().cpu(), value):
                raise RuntimeError(f"Exact weight verification failed for {name}")
        return {"loaded_names": sorted(expected_names), "verified_tensors": len(weights)}

    reports = engine.apply_model(apply)
    if len(reports) != 1:
        raise RuntimeError("Weight synchronization requires exactly one TP=1 worker")
    engine.reset_prefix_cache()
    return {"sha256": expected_sha256, **reports[0]}


def normalize_outputs(outputs, prompts, eos_token_ids, max_new_tokens):
    if len(outputs) != len(prompts):
        raise RuntimeError("vLLM returned an unexpected number of generations")
    results = []
    for request, prompt in zip(outputs, prompts, strict=True):
        if not request.finished or list(request.prompt_token_ids) != prompt:
            raise RuntimeError("vLLM returned an unfinished or mismatched prompt")
        if len(request.outputs) != 1:
            raise RuntimeError("vLLM returned more than one completion per prompt")
        completion = request.outputs[0]
        ids = list(completion.token_ids)
        if not ids or len(ids) > max_new_tokens:
            raise RuntimeError("vLLM returned an invalid generation length")
        if completion.finish_reason == "stop":
            if ids[-1] not in eos_token_ids:
                raise RuntimeError("vLLM stopped without an observed sampled EOS token")
            reason = "eos"
        elif completion.finish_reason == "length" and len(ids) == max_new_tokens:
            reason = "length"
        else:
            raise RuntimeError(f"Unexpected vLLM finish reason/length: {completion.finish_reason}")
        if any(token in eos_token_ids for token in ids[:-1]):
            raise RuntimeError("vLLM emitted tokens after EOS")
        results.append({"token_ids": ids, "finish_reason": reason})
    return results


def create_engine(settings: dict):
    # Set these before any vLLM imports. The external process is already isolated.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
    import vllm.platforms as platforms

    if platforms.current_platform.is_unspecified():
        # v0.11.2's CUDA probe incorrectly rejects working CUDA when NVML is broken.
        # Select its bundled fallback only in this process; never edit site-packages.
        platforms.builtin_platform_plugins["cuda"] = (
            lambda: "vllm.platforms.cuda.NonNvmlCudaPlatform"
        )
        platforms._current_platform = None
    from vllm import LLM

    dtype = settings.get("dtype", "float32")
    if dtype not in ("float32", "float", "fp32"):
        raise ValueError("This worker requires FP32 generation")
    model = Path(settings["model"]).resolve()
    if not model.is_relative_to(APPROVED_ROOT):
        raise ValueError("Model path must stay under the approved root")
    return LLM(
        model=str(model), tokenizer=str(model), dtype="float32",
        seed=int(settings.get("seed", 0)), generation_config="vllm",
        enforce_eager=True, max_model_len=int(settings.get("max_model_len", 8192)),
        max_num_seqs=int(settings.get("max_num_seqs", 32)),
        max_num_batched_tokens=int(settings.get("max_num_batched_tokens", 4096)),
        gpu_memory_utilization=float(settings.get("gpu_memory_utilization", 0.25)),
        enable_prefix_caching=False, tensor_parallel_size=1, disable_log_stats=True,
    )


def handle_request(engine, settings: dict, work_dir: Path, request: dict):
    if request["op"] == "sync":
        return apply_weight_file(engine, Path(request["path"]), request["sha256"], work_dir)
    if request["op"] != "generate":
        raise ValueError(f"Unknown vLLM operation: {request['op']}")
    from vllm import SamplingParams

    prompts = request["prompt_token_ids"]
    max_tokens = request["max_new_tokens"]
    eos = request["eos_token_ids"]
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not prompts:
        return []
    for prompt in prompts:
        if not prompt or any(not isinstance(token, int) or token < 0 for token in prompt):
            raise ValueError("Prompts must contain nonnegative token IDs")
        if len(prompt) + max_tokens > int(settings.get("max_model_len", 8192)):
            raise ValueError("Requested prompt and generation exceed max_model_len")
    params = SamplingParams(
        n=1, temperature=0.0, top_p=1.0, max_tokens=max_tokens,
        stop_token_ids=eos, ignore_eos=True, detokenize=False,
        seed=int(settings.get("seed", 0)),
    )
    outputs = engine.generate(
        [{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False,
    )
    return normalize_outputs(outputs, prompts, eos, max_tokens)


def main() -> None:
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    # Exit with the controller even if it is killed without invoking client.close().
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Unable to set parent-death signal")
    if os.getppid() != args.parent_pid:
        raise RuntimeError("vLLM controller exited before startup")
    settings_path = Path(args.settings).resolve()
    socket_path = Path(args.socket).resolve()
    for path in (settings_path, socket_path):
        if not path.is_relative_to(APPROVED_ROOT):
            raise ValueError("Worker paths must stay under the approved root")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        listener.listen(1)
        engine = create_engine(settings)
        listener.settimeout(900)
        connection, _ = listener.accept()
        with connection, connection.makefile("rwb") as stream:
            send_message(stream, {"ok": True, "ready": True, "pid": os.getpid(),
                                  "backend": "vllm", "dtype": "float32"})
            while True:
                try:
                    request = receive_message(stream)
                except EOFError:
                    return
                try:
                    result = handle_request(engine, settings, settings_path.parent, request)
                    send_message(stream, {"ok": True, "result": result})
                except Exception as error:
                    traceback.print_exc()
                    send_message(stream, {"ok": False, "error": f"{type(error).__name__}: {error}"})
                    return  # A failed update may be partial; this engine must never run again.


if __name__ == "__main__":
    main()
