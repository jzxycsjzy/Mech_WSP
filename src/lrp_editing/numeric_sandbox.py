"""Explicit Linux numerical sandbox for hosts that cannot create user namespaces.

Landlock restricts file *content* access, not stat/path metadata visibility. The
only permitted filesystem operations are reads under the CPU runtime, /usr,
the exact numerical inputs directory and hardware-only /proc/cpuinfo. No
filesystem writes are allowed. A
seccomp filter blocks networking, process creation/execution, external process
access, IPC and kernel interfaces. There is no permissive fallback.
"""

import ctypes
import errno
import json
import os
import platform
import resource
import signal
import sys
from pathlib import Path


class Ruleset(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class Filter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32),
    ]


class Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Filter))]


def _libc():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Landlock numerical sandbox requires Linux x86_64")
    result = ctypes.CDLL(None, use_errno=True)
    result.syscall.restype = ctypes.c_long
    return result


def _checked(result, action):
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{action}: {os.strerror(code)}")
    return result


def landlock_abi():
    abi = _checked(_libc().syscall(444, 0, 0, 1), "Landlock version query")
    if abi < 7:
        raise RuntimeError(f"Landlock ABI 7 or newer required, found {abi}")
    return abi


def restrict_filesystem(read_roots):
    libc = _libc()
    landlock_abi()
    _checked(libc.prctl(38, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
    # ABI 7 handles filesystem operations 0..15, TCP bind/connect, and scopes
    # abstract Unix sockets and signals to the sandbox's own Landlock domain.
    attr = Ruleset((1 << 16) - 1, 3, 3)
    fd = _checked(libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0), "Landlock ruleset")
    try:
        for root in sorted(set(str(Path(path).resolve(strict=True)) for path in read_roots)):
            path = Path(root)
            if root == "/" or not (path.is_dir() or path.is_file()):
                raise ValueError("Sandbox allowlist entries must be explicit read paths")
            parent_fd = os.open(root, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule((1 << 2) | ((1 << 3) if path.is_dir() else 0), parent_fd)
                _checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0), "Landlock read rule")
            finally:
                os.close(parent_fd)
        _checked(libc.syscall(446, fd, 0), "Landlock enforcement")
    finally:
        os.close(fd)


def restrict_syscalls():
    libc = _libc()
    # classic BPF: load architecture, reject non-x86_64/x32, then syscall IDs.
    kill, allow, denied = 0x80000000, 0x7FFF0000, 0x00050000 | errno.EPERM
    instructions = [
        (0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, kill),
        (0x20, 0, 0, 0), (0x45, 0, 1, 0x40000000), (0x06, 0, 0, kill),
    ]
    # Thread creation is needed by BLAS/PyTorch. clone3 cannot inspect an opaque
    # userspace struct in BPF; ENOSYS makes glibc use inspectable legacy clone.
    instructions += [(0x15, 0, 1, 435), (0x06, 0, 0, 0x00050000 | errno.ENOSYS)]
    required = 0x100 | 0x200 | 0x400 | 0x800 | 0x10000  # VM, FS, FILES, SIGHAND, THREAD
    permitted = required | 0x40000 | 0x80000 | 0x100000 | 0x200000 | 0x1000000
    clone_checks = [
        (0x20, 0, 0, 20), (0x15, 1, 0, 0), (0x06, 0, 0, denied),
        (0x20, 0, 0, 16), (0x45, 0, 1, (~permitted) & 0xFFFFFFFF),
        (0x06, 0, 0, denied), (0x54, 0, 0, required),
        (0x15, 1, 0, required), (0x06, 0, 0, denied), (0x06, 0, 0, allow),
    ]
    instructions += [(0x15, 0, len(clone_checks), 56), *clone_checks]
    # prlimit64 is needed by Python's resource module, but only for this process.
    self_limit = [
        (0x20, 0, 0, 16), (0x15, 0, 3, 0), (0x20, 0, 0, 20),
        (0x15, 0, 1, 0), (0x06, 0, 0, allow), (0x06, 0, 0, denied),
    ]
    instructions += [(0x15, 0, len(self_limit), 302), *self_limit]
    # NumPy fromfile duplicates a read FD with CLOEXEC and fdopen checks flags.
    # Permit only descriptor duplication/status; no record locks or ownership.
    descriptor_ops = [(0x20, 0, 0, 24)]
    for operation in (0, 1, 2, 3, 4, 1030):
        descriptor_ops += [(0x15, 0, 1, operation), (0x06, 0, 0, allow)]
    descriptor_ops.append((0x06, 0, 0, denied))
    instructions += [(0x15, 0, len(descriptor_ops), 72), *descriptor_ops]
    # Default deny, including unknown future syscalls. This permits numerical
    # memory, thread synchronization, clocks, self limits/info, read-oriented
    # file access (also checked by Landlock), and existing stdio/local pipes.
    # No sockets, file metadata mutations, process control, IPC, io_uring,
    # namespaces, kernel APIs, prctl changes, or arbitrary ioctl/fcntl remain.
    permitted_calls = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 32, 33, 35, 36, 37, 38,
        39, 60, 63, 78, 79, 80, 81, 89, 95, 96, 97, 98, 99, 100, 102,
        104, 107, 108, 110, 111, 115, 118, 120, 121, 124, 127, 128, 130,
        131, 140, 143, 145, 146, 147, 148, 158, 160, 186, 201, 202, 204,
        213, 217, 218, 219, 228, 229, 230, 231, 232, 233, 257, 262, 267,
        269, 270, 271, 273, 281, 283, 284, 286, 287, 290, 291, 292, 293,
        295, 296, 309, 318, 327, 328, 332, 334, 436, 439, 441, 449,
        454, 455, 456,
    }
    for syscall in sorted(permitted_calls):
        instructions += [(0x15, 0, 1, syscall), (0x06, 0, 0, allow)]
    instructions.append((0x06, 0, 0, denied))
    array = (Filter * len(instructions))(*(Filter(*item) for item in instructions))
    program = Program(len(instructions), array)
    # TSYNC covers any native threads already started by trusted library imports.
    result = _checked(libc.syscall(317, 1, 1, ctypes.byref(program)), "seccomp TSYNC enforcement")
    if result != 0:
        raise RuntimeError("seccomp filter could not synchronize every thread")


def main():
    if len(sys.argv) != 3:
        raise ValueError("Usage: numeric_sandbox.py WORKER INPUT_DIRECTORY")
    worker = Path(sys.argv[1]).resolve(strict=True)
    inputs = Path(sys.argv[2]).resolve(strict=True)
    if worker.name != "numeric_worker.py" or not inputs.is_dir():
        raise ValueError("Invalid numerical worker paths")
    expected_parent = int(os.environ["LRP_NUMERIC_PARENT_PID"])
    _checked(_libc().prctl(1, signal.SIGKILL, 0, 0, 0), "PR_SET_PDEATHSIG")
    if os.getppid() != expected_parent:
        raise RuntimeError("Numerical worker parent exited during startup")
    worker_code = compile(worker.read_bytes(), str(worker), "exec")
    # Trusted imports happen before enforcement, but no user code/catalog is run.
    import numpy  # noqa: F401
    import torch

    if torch.version.cuda is not None:
        raise RuntimeError("The numerical sandbox requires CPU-only PyTorch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Landlock must be installed before any native threads start")
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    _checked(_libc().prctl(4, 0, 0, 0, 0), "PR_SET_DUMPABLE")
    # No credentials or host environment survive. The launcher supplies this
    # same minimal environment before imports; clear again before user execution.
    os.environ.clear()
    os.environ.update({"PATH": "/usr/bin", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
                       "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""})
    # cpuinfo contains hardware descriptors, required by lazy CPU-only Torch
    # dispatch. No other /proc content, process state or environment is exposed.
    restrict_filesystem(["/usr", sys.prefix, sys.base_prefix, inputs, "/proc/cpuinfo"])
    restrict_syscalls()
    sys.argv = [str(worker), str(inputs / "catalog.json")]
    exec(worker_code, {"__name__": "__main__", "__file__": str(worker)})


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        print(json.dumps({"type": "sandbox_error", "error": f"{type(error).__name__}: {error}"}), flush=True)
        raise SystemExit(1)
