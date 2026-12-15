import base64
import json
import os
import re
import select
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .io import append_jsonl, file_hash


def numeric_runtime(executable):
    mode = os.environ.get("LRP_NUMERIC_SANDBOX", "bwrap")
    if mode not in ("bwrap", "landlock"):
        raise ValueError(f"Unknown numerical sandbox: {mode}")
    bwrap = shutil.which("bwrap")
    if mode == "bwrap" and not bwrap:
        raise RuntimeError("The numerical workspace requires bubblewrap; no unsafe fallback")
    info = subprocess.check_output(
        [
            executable,
            "-I",
            "-c",
            "import sys,torch,numpy,json;"
            "print(json.dumps(dict(prefix=sys.prefix,base=sys.base_prefix,python=sys.version,"
            "torch=torch.__version__,numpy=numpy.__version__,cuda=torch.version.cuda)))",
        ],
        text=True,
        timeout=30,
    )
    result = json.loads(info)
    if result["cuda"] is not None:
        raise ValueError("numeric_python must use a CPU-only PyTorch installation")
    if mode == "landlock":
        from .numeric_sandbox import landlock_abi

        result.update(sandbox="landlock-seccomp-v1", landlock_abi=landlock_abi())
    else:
        result["bubblewrap"] = subprocess.check_output([bwrap, "--version"], text=True).strip()
    result["interpreter_sha256"] = file_hash(Path(executable).resolve())
    return result


class NumericWorkspace:
    def __init__(self, weights, cases, root, executable, timeout=120):
        self.weights, self.root, self.timeout = weights, Path(root), timeout
        self.inputs = self.root / "inputs"
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.probes, self.evaluations, self.exports = {}, {}, {}
        self.backups = {}
        self.process, self.buffer = None, b""
        self.calls = 0
        self.executable = str(Path(executable).absolute())
        self._catalog = {
            "weights": {k: v["shape"] for k, v in weights.architecture.items()},
            "cases": json.loads(json.dumps(cases, allow_nan=False)),
        }
        self._json(
            self.inputs / "catalog.json",
            self._catalog,
        )

    @staticmethod
    def _json(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=4, allow_nan=False) + "\n")

    def extend_cases(self, cases):
        """Refresh host-owned CASES while preserving numerical variables and budgets."""
        cases = json.loads(json.dumps(cases, allow_nan=False))
        if not isinstance(cases, dict):
            raise ValueError("Numerical cases must be a mapping")
        existing = self._catalog["cases"]
        if any(key in existing and existing[key] != value for key, value in cases.items()):
            raise ValueError("Numerical parent case evidence conflicts with existing cases")
        existing.update(cases)
        self._json(self.inputs / "catalog.json", self._catalog)
        if self.process is None:
            return
        try:
            self._send({"type": "update_cases", "cases": existing})
            response = self._receive(time.monotonic() + self.timeout)
            if response != {"type": "cases_updated", "ok": True}:
                raise ValueError("Numerical worker did not accept updated cases")
        except BaseException:
            self.stop()
            raise

    def start(self):
        if self.process is not None:
            return
        runtime = numeric_runtime(self.executable)
        self._sandbox_mode = os.environ.get("LRP_NUMERIC_SANDBOX", "bwrap")
        command = [
            shutil.which("bwrap"),
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--remount-ro",
            "/proc",
            "--dev",
            "/dev",
            "--dir",
            "/tmp",
            "--dir",
            "/work",
        ]
        for path in sorted({runtime["prefix"], runtime["base"]}):
            command += ["--ro-bind", path, path]
        command += [
            "--ro-bind",
            str(self.inputs),
            "/inputs",
            "--ro-bind",
            str(Path(__file__).with_name("numeric_worker.py")),
            "/worker.py",
            "--chdir",
            "/work",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "4",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "4",
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "",
            "--remount-ro",
            "/",
            "--",
            self.executable,
            "-I",
            "-B",
            "/worker.py",
        ]
        process_options = {}
        if self._sandbox_mode == "landlock":
            command = [
                self.executable, "-I", "-B",
                str(Path(__file__).with_name("numeric_sandbox.py")),
                str(Path(__file__).with_name("numeric_worker.py")), str(self.inputs.resolve()),
            ]
            process_options = {
                "cwd": self.inputs.resolve(),
                "env": {"PATH": "/usr/bin", "PYTHONDONTWRITEBYTECODE": "1",
                        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "LRP_NUMERIC_PARENT_PID": str(os.getpid()),
                        "CUDA_VISIBLE_DEVICES": ""},
            }
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            **process_options,
        )
        try:
            ready = self._receive(time.monotonic() + 30)
            if ready != {"type": "ready", "cpu_only": True}:
                raise RuntimeError(f"Numerical worker did not become ready: {ready}")
        except BaseException:
            self.stop()
            raise

    def _receive(self, deadline):
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError("Numerical block timed out; worker variables were discarded")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError(f"Numerical worker exited: {self.buffer[-2000:]!r}")
            self.buffer += data
            if len(self.buffer) > 96 << 20:
                raise ValueError("Numerical worker exceeded the message-size limit")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def _send(self, value):
        self.process.stdin.write((json.dumps(value, allow_nan=False) + "\n").encode())
        self.process.stdin.flush()

    def _quota(self, additional=0):
        size = sum(path.stat().st_size for path in self.inputs.iterdir() if path.is_file())
        if size + additional > 4 << 30:
            raise ValueError("Numerical input/analysis storage exceeds the 4 GiB session quota")
        if shutil.disk_usage(self.root).free < (8 << 30) + additional:
            raise ValueError("Insufficient free disk for numerical artifacts")

    def _name(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError("Artifact names must be 1..64 letters, digits, underscores or hyphens")
        return name

    @staticmethod
    def _array(request, limit):
        shape = request["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) > 4
            or any(type(n) is not int or n < 1 for n in shape)
        ):
            raise ValueError("Invalid numerical array shape")
        size = 1
        for dimension in shape:
            size *= dimension
        if size * 4 > limit:
            raise ValueError("Numerical array exceeds byte limit")
        data = base64.b64decode(request["data"], validate=True)
        if len(data) != size * 4:
            raise ValueError("Numerical array length does not match shape")
        array = np.frombuffer(data, dtype="<f4").reshape(shape).copy()
        if not np.isfinite(array).all():
            raise ValueError("Numerical arrays must be finite")
        return array

    def _backup(self, name):
        name = self.weights._check_layer_policy(name)
        if name not in self.backups:
            self.backups[name] = self.weights._tensor(name).cpu().clone()
        return name

    def _input_path(self, path):
        if getattr(self, "_sandbox_mode", "bwrap") == "landlock":
            return str(path.resolve())
        return f"/inputs/{path.name}"

    def _rpc(self, request):
        action = request["action"]
        if action == "load":
            name = self.weights._name(request["name"])
            original = request["original"]
            if type(original) is not bool:
                raise ValueError("original must be boolean")
            key = (name, "parent" if original else self.weights.revision)
            if key not in self.exports:
                value = self.weights._tensor(name, original).float().cpu().numpy()
                self._quota(value.nbytes + 256)
                path = self.inputs / f"weight_{len(self.exports)}.npy"
                np.save(path, value, allow_pickle=False)
                self.exports[key] = path
            return self._input_path(self.exports[key])
        if action == "save_edit":
            name = self.weights._name(request["name"])
            if name in self.weights.protected_parameters:
                raise ValueError(f"Protected parameter: {name}")
            value = torch.from_numpy(self._array(request, 64 << 20))
            if list(value.shape) != self.weights.architecture[name]["shape"]:
                raise ValueError("Edited tensor shape changed")
            self._backup(name)
            return self.weights._commit(name, (...,), value, request["reason"], "python_save_edit")
        if action == "drop_edit":
            name = self._backup(request["name"])
            return self.weights.reset(name)
        if action == "edited":
            return self.weights.changed_names()
        if action == "probe":
            return self._input_path(self.probes[request["probe_id"]])
        if action == "evaluation":
            return self.evaluations[request["evaluation_id"]]
        if action in ("save_note", "read_note", "save_array", "load_array"):
            name = self._name(request["name"])
            suffix = ".json" if action.endswith("note") else ".npy"
            path = self.inputs / f"analysis_{name}{suffix}"
            if action == "save_note":
                text = request["text"]
                if not isinstance(text, str) or len(text) > 20000:
                    raise ValueError("Notes must contain at most 20000 characters")
                self._quota(len(text.encode()) + 256)
                self._json(path, text)
            elif action == "save_array":
                array = self._array(request, 32 << 20)
                self._quota(array.nbytes + 256)
                np.save(path, array, allow_pickle=False)
            elif action == "read_note":
                return json.loads(path.read_text())
            elif not path.is_file():
                raise ValueError("Unknown analysis array")
            return self._input_path(path)
        raise ValueError(f"Unknown numerical operation: {action}")

    def add_probe(self, probe_id, arrays):
        self._name(probe_id)
        self._quota(sum(value.nbytes for value in arrays.values()) + 65536)
        path = self.inputs / f"{probe_id}.npz"
        np.savez(path, **arrays)
        self.probes[probe_id] = path
        return {"sha256": file_hash(path), "bytes": path.stat().st_size}

    def execute(self, code):
        if not isinstance(code, str) or not code.strip() or len(code) > 64000:
            raise ValueError("Supply 1..64000 characters of numerical Python")
        self.start()
        self.calls += 1
        self.backups = {}
        deadline = time.monotonic() + self.timeout
        self._send({"code": code})
        try:
            while True:
                message = self._receive(deadline)
                if message.get("type") == "result":
                    if not message.get("ok"):
                        self._rollback()
                    append_jsonl(
                        self.root / "python.jsonl",
                        {
                            "block": self.calls,
                            "code": code,
                            "result": message,
                            "weight_revision": self.weights.revision,
                        },
                    )
                    return message
                if message.get("type") != "rpc":
                    raise ValueError("Invalid numerical worker message")
                try:
                    result = self._rpc(message)
                    reply = {"ok": True, "result": result}
                except (ValueError, KeyError, TypeError, OSError) as error:
                    reply = {"ok": False, "error": str(error)}
                append_jsonl(
                    self.root / "operations.jsonl",
                    {
                        "block": self.calls,
                        "request": {k: v for k, v in message.items() if k != "data"},
                        "ok": reply["ok"],
                    },
                )
                self._send(reply)
        except BaseException:
            self._rollback()
            self.stop()
            raise
        finally:
            self.backups = {}

    def _rollback(self):
        for name in self.backups:
            self.weights._check_layer_policy(name)
        with torch.no_grad():
            for name, value in self.backups.items():
                self.weights.parameters[name].copy_(value)
        if self.backups:
            self.weights.revision += 1
            append_jsonl(
                self.weights.root / "edits.jsonl",
                {
                    "operation": "python_block_rollback",
                    "names": list(self.backups),
                    "revision": self.weights.revision,
                },
            )

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=10)
            for stream in (self.process.stdin, self.process.stdout):
                stream.close()
            self.process = None
            self.buffer = b""

    def close(self):
        self.stop()
        for path in self.exports.values():
            path.unlink(missing_ok=True)
        self.exports.clear()
