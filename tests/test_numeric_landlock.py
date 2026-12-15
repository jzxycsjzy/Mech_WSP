"""Real-kernel checks for the explicit Landlock numerical worker option."""

import os
import platform
import select
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lrp_editing.config import WeightConfig
from lrp_editing.numeric import NumericWorkspace
from lrp_editing.weights import WeightStore


pytestmark = pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() != "x86_64",
    reason="Landlock/seccomp integration needs Linux x86_64",
)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("LRP_NUMERIC_SANDBOX", "landlock")
    monkeypatch.setenv("SANDBOX_SECRET_SENTINEL", "must-not-be-inherited")
    monkeypatch.setattr(
        "lrp_editing.numeric.shutil.disk_usage", lambda _: SimpleNamespace(free=16 << 30)
    )
    executable = os.environ.get("LRP_NUMERIC_PYTHON")
    if not executable or not Path(executable).is_file():
        pytest.skip("Set LRP_NUMERIC_PYTHON to a CPU-only PyTorch interpreter")
    weights = WeightStore(
        torch.nn.Linear(3, 2, bias=False), "synthetic", tmp_path / "weights", WeightConfig()
    )
    workspace = NumericWorkspace(weights, {}, tmp_path / "numeric", executable)
    yield workspace
    workspace.close()


def test_landlock_numpy_loading_and_persistent_worker(workspace):
    result = workspace.execute(
        "import os\n"
        "assert 'SANDBOX_SECRET_SENTINEL' not in os.environ\n"
        "assert 'HOME' not in os.environ\n"
        "assert torch.version.cuda is None and not torch.is_grad_enabled()\n"
        "W=load_original('weight')\n"
        "u,s,v=np.linalg.svd(W.numpy(), full_matrices=False)\n"
        "assert np.allclose((u*s)@v,W.numpy())\n"
        "save_array('singular_values',s)\n"
        "save_note('kernel','verified')\n"
        "print('svd-ok')"
    )
    assert result["ok"], result
    assert "svd-ok" in result["output"]
    result = workspace.execute(
        "assert np.allclose(load_array('singular_values'),s)\n"
        "assert read_note('kernel')=='verified'\n"
        "save_edit('weight',W+0.01,'controlled CPU integration test')"
    )
    assert result["ok"], result
    before = workspace.weights.parameters["weight"].detach().clone()
    result = workspace.execute(
        "save_edit('weight',W+1,'temporary failure test')\n"
        "raise RuntimeError('deliberate rollback')"
    )
    assert not result["ok"] and "deliberate rollback" in result["error"]
    torch.testing.assert_close(workspace.weights.parameters["weight"], before)
    workspace.weights.protected_parameters.add("weight")
    result = workspace.execute("save_edit('weight',W+1,'forbidden protected edit')")
    assert not result["ok"] and "Protected" in result["error"]
    torch.testing.assert_close(workspace.weights.parameters["weight"], before)


def test_landlock_denies_reads_and_all_file_writes(workspace, tmp_path):
    sentinel = tmp_path / "private-sentinel.txt"
    sentinel.write_text("private payload")
    sentinel_stat = sentinel.stat()
    outside = tmp_path / "outside-write"
    inside = workspace.inputs / "inside-write"
    alias = workspace.inputs / "outside-symlink"
    alias.symlink_to(sentinel)
    for expression in (
        f"open({str(sentinel)!r}).read()",
        f"open({str(alias)!r}).read()",
        "open('/proc/self/environ','rb').read()",
        f"open({str(inside)!r},'w')",
        f"open({str(outside)!r},'w')",
        f"open({str(workspace.inputs / 'catalog.json')!r},'w')",
        f"import os; os.chmod({str(sentinel)!r},0o777)",
        f"import os; os.utime({str(sentinel)!r},(1,1))",
        f"import os; os.setxattr({str(sentinel)!r},'user.test',b'unsafe')",
    ):
        result = workspace.execute(expression)
        assert not result["ok"] and "PermissionError" in result["error"], result
    assert sentinel.read_text() == "private payload"
    assert sentinel.stat().st_mode == sentinel_stat.st_mode
    assert sentinel.stat().st_mtime_ns == sentinel_stat.st_mtime_ns
    assert not inside.exists() and not outside.exists()


def test_seccomp_blocks_raw_network_process_and_kernel_syscalls(workspace):
    result = workspace.execute(
        "import ctypes,errno,os,socket,subprocess\n"
        "libc=ctypes.CDLL(None,use_errno=True)\n"
        "libc.syscall.restype=ctypes.c_long\n"
        # Calls deliberately bypass Python audit hooks. Arguments must never execute.
        "for nr in (16,41,53,56,57,58,59,73,90,91,92,93,94,101,132,141,142,144,157,165,188,189,190,"
        "191,192,193,194,195,196,197,198,199,203,235,240,241,242,243,244,245,251,256,260,261,268,"
        "272,280,298,303,304,308,310,311,312,"
        "313,321,322,323,424,425,426,427,428,429,430,431,432,433,434,438,440,442,448,452,460,463,464,465,466,469):\n"
        "    ctypes.set_errno(0)\n"
        "    assert libc.syscall(nr,0,0,0,0,0,0)==-1,(nr,'allowed')\n"
        "    assert ctypes.get_errno()==errno.EPERM,(nr,ctypes.get_errno())\n"
        "ctypes.set_errno(0)\n"
        "assert libc.syscall(435,0,0)==-1 and ctypes.get_errno()==errno.ENOSYS\n"
        "ctypes.set_errno(0)\n"
        "assert libc.syscall(302,os.getpid(),0,0,0)==-1 and ctypes.get_errno()==errno.EPERM\n"
        "for command in (6,7,8,37,38):\n"
        "    ctypes.set_errno(0)\n"
        "    assert libc.syscall(72,0,command,0)==-1 and ctypes.get_errno()==errno.EPERM\n"
        "for operation in (lambda:socket.socket(),lambda:subprocess.run(['/usr/bin/true'])):\n"
        "    try: operation()\n"
        "    except PermissionError: pass\n"
        "    else: raise AssertionError('unsafe operation allowed')\n"
        "print('kernel-denials-ok')"
    )
    assert result["ok"], result
    assert "kernel-denials-ok" in result["output"]


def test_pthread_inherits_sandbox_and_x32_cannot_bypass_it(workspace, tmp_path):
    secret = tmp_path / "thread-secret"
    secret.write_text("private payload")
    result = workspace.execute(
        "import threading\n"
        "observed=[]\n"
        "def probe():\n"
        f"    try: open({str(secret)!r}).read()\n"
        "    except PermissionError: observed.append('denied')\n"
        "thread=threading.Thread(target=probe)\n"
        "thread.start(); thread.join()\n"
        "assert observed==['denied']\n"
        "assert torch.mm(torch.ones(256,256),torch.ones(256,256))[0,0].item()==256"
    )
    assert result["ok"], result
    with pytest.raises(RuntimeError, match="worker exited"):
        workspace.execute("import ctypes; ctypes.CDLL(None).syscall(0x40000000 | 39)")


def test_unknown_sandbox_option_fails_closed(workspace, monkeypatch):
    monkeypatch.setenv("LRP_NUMERIC_SANDBOX", "unknown")
    with pytest.raises(ValueError, match="sandbox"):
        workspace.start()
    assert workspace.process is None


def test_landlock_worker_dies_with_parent(tmp_path):
    executable = os.environ.get("LRP_NUMERIC_PYTHON")
    if not executable or not Path(executable).is_file():
        pytest.skip("Set LRP_NUMERIC_PYTHON to a CPU-only PyTorch interpreter")
    parent_code = (
        "import sys\nfrom types import SimpleNamespace\n"
        "from lrp_editing.numeric import NumericWorkspace\n"
        "worker=NumericWorkspace(SimpleNamespace(architecture={}),{},sys.argv[1],sys.argv[2])\n"
        "worker.start()\nprint(worker.process.pid,flush=True)\ninput()\n"
    )
    parent = subprocess.Popen(
        [executable, "-B", "-c", parent_code, str(tmp_path / "parent-death"), executable],
        env={
            **os.environ,
            "LRP_NUMERIC_SANDBOX": "landlock",
            "PYTHONPATH": os.pathsep.join(filter(None, (
                str(Path(__file__).resolve().parents[1] / "src"),
                os.environ.get("PYTHONPATH"),
            ))),
        },
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    worker_pid = None
    try:
        assert select.select([parent.stdout], [], [], 20)[0], "Worker startup timed out"
        line = parent.stdout.readline()
        assert line, parent.stderr.read().decode()
        worker_pid = int(line)
        parent.kill()
        parent.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = Path(f"/proc/{worker_pid}/stat")
            if not state.exists() or state.read_text().split()[2] == "Z":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Numerical worker survived parent death")
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=5)
        if worker_pid:
            try:
                os.kill(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for stream in (parent.stdin, parent.stdout, parent.stderr):
            stream.close()
