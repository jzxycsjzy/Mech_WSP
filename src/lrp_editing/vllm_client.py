"""Synchronous transport to one persistent, isolated vLLM process."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

APPROVED_ROOT = Path(
    os.environ.get("MECH_WSP_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def send_message(stream: BinaryIO, message: dict) -> None:
    payload = json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("vLLM transport message is too large")
    stream.write(payload)
    stream.flush()


def receive_message(stream: BinaryIO) -> dict:
    payload = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not payload:
        raise EOFError("vLLM worker disconnected")
    if len(payload) > MAX_MESSAGE_BYTES or not payload.endswith(b"\n"):
        raise RuntimeError("Invalid vLLM transport message length")
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise RuntimeError("vLLM transport message must be an object")
    return result


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class VllmClient:
    def __init__(self, python_executable: str, work_dir: Path, settings: dict):
        self.python_executable = str(python_executable)
        self.work_dir = Path(work_dir).resolve()
        if not self.work_dir.is_relative_to(APPROVED_ROOT.resolve()):
            raise ValueError("vLLM work_dir must stay under the approved root")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.settings = dict(settings)
        self._startup_timeout = float(settings.get("startup_timeout", 900))
        self._request_timeout = float(settings.get("request_timeout", 1800))
        self._socket = None
        self._stream = None
        self._process = None
        self._log = None
        self._socket_dir = None
        self._closed = False
        self._lock = threading.RLock()
        self.metadata: dict[str, Any] = {}
        atexit.register(self.close)

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("vLLM client is closed")
        if self._socket is not None:
            return
        self._socket_dir = APPROVED_ROOT / "temp" / ("vl-" + uuid.uuid4().hex[:12])
        self._socket_dir.mkdir(parents=True, mode=0o700)
        socket_path = self._socket_dir / "engine.sock"
        if len(os.fsencode(socket_path)) >= 108:
            raise ValueError("vLLM UNIX socket path exceeds platform limit")
        settings_path = self.work_dir / "engine_settings.json"
        settings_path.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")
        env = os.environ.copy()
        source_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
        env.update(
            PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_ATTENTION_BACKEND="TRITON_ATTN",
            VLLM_NO_USAGE_STATS="1", VLLM_DO_NOT_TRACK="1",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        )
        cache = self.work_dir / "cache"
        for key, subdir in {
            "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
            "XDG_CACHE_HOME": "xdg", "HF_HOME": "huggingface",
            "TORCH_HOME": "torch", "VLLM_CACHE_ROOT": "vllm",
            "VLLM_CONFIG_ROOT": "vllm_config", "TRITON_CACHE_DIR": "triton",
            "TORCHINDUCTOR_CACHE_DIR": "inductor", "CUDA_CACHE_PATH": "cuda",
        }.items():
            directory = cache / subdir
            directory.mkdir(parents=True, exist_ok=True)
            env[key] = str(directory)
        self._log = (self.work_dir / "engine.log").open("ab", buffering=0)
        command = [
            self.python_executable, "-u", "-B", "-m", "lrp_editing.vllm_worker",
            "--socket", str(socket_path), "--settings", str(settings_path),
            "--parent-pid", str(os.getpid()),
        ]
        try:
            # Keep the controller's process group; only this child is terminated by close().
            self._process = subprocess.Popen(
                command, cwd=str(APPROVED_ROOT), env=env, stdin=subprocess.DEVNULL,
                stdout=self._log, stderr=subprocess.STDOUT, start_new_session=False,
            )
            deadline = time.monotonic() + self._startup_timeout
            while True:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"vLLM worker exited during startup: {self.work_dir / 'engine.log'}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("vLLM worker startup timed out")
                connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.settimeout(remaining)
                try:
                    connection.connect(str(socket_path))
                except (FileNotFoundError, ConnectionRefusedError):
                    connection.close()
                    time.sleep(min(0.1, remaining))
                    continue
                self._socket = connection
                self._stream = connection.makefile("rwb")
                ready = receive_message(self._stream)
                if not ready.get("ok") or not ready.get("ready"):
                    raise RuntimeError(f"vLLM startup failed: {ready}")
                self.metadata = ready
                connection.settimeout(self._request_timeout)
                return
        except BaseException:
            self.close()
            raise

    def _request(self, payload: dict) -> Any:
        with self._lock:
            self._ensure_started()
            try:
                send_message(self._stream, payload)
                response = receive_message(self._stream)
                if response.get("ok") is not True:
                    raise RuntimeError(f"vLLM worker failed: {response.get('error', response)}")
                return response["result"]
            except BaseException:
                self.close()
                raise

    def generate(
        self, prompt_token_ids: list[list[int]], max_new_tokens: int,
        eos_token_ids: list[int],
    ) -> list[dict]:
        return self._request({
            "op": "generate", "prompt_token_ids": prompt_token_ids,
            "max_new_tokens": max_new_tokens, "eos_token_ids": eos_token_ids,
        })

    def sync_weights(self, tensors: dict) -> dict:
        import torch
        from safetensors.torch import save_file

        with self._lock:
            if not tensors:
                raise ValueError("Cannot synchronize an empty weight update")
            snapshot = {}
            for name, tensor in tensors.items():
                if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                    raise ValueError(f"Weight {name} must be an FP32 CPU tensor")
                snapshot[name] = tensor.detach().contiguous().clone()
            path = self.work_dir / "weights.safetensors"
            temporary = path.with_suffix(".tmp")
            save_file(snapshot, str(temporary))
            os.replace(temporary, path)
            checksum = file_sha256(path)
            result = self._request({"op": "sync", "path": str(path), "sha256": checksum})
            if (not isinstance(result, dict) or result.get("sha256") != checksum
                    or result.get("verified_tensors") != len(snapshot)):
                self.close()
                raise RuntimeError("vLLM weight synchronization acknowledgement does not match")
            return result

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            if self._stream is not None:
                with contextlib.suppress(Exception):
                    self._stream.close()
                self._stream = None
            if self._socket is not None:
                with contextlib.suppress(Exception):
                    self._socket.close()
                self._socket = None
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=10)
            if self._log is not None:
                self._log.close()
            if self._socket_dir is not None:
                with contextlib.suppress(FileNotFoundError):
                    (self._socket_dir / "engine.sock").unlink()
                with contextlib.suppress(OSError):
                    self._socket_dir.rmdir()
