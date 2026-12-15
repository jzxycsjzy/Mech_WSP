"""CPU worker launched only after kernel numerical-sandbox enforcement."""

import ast
import base64
import contextlib
import io
import json
import math
import resource
import sys
import traceback

import numpy as np
import torch

torch.set_num_threads(4)
torch.set_grad_enabled(False)
resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
wire = sys.stdout


def send(value):
    wire.write(json.dumps(value, allow_nan=False) + "\n")
    wire.flush()


def rpc(action, **arguments):
    send({"type": "rpc", "action": action, **arguments})
    result = json.loads(sys.stdin.readline())
    if not result["ok"]:
        raise ValueError(result["error"])
    return result["result"]


def load(name):
    return torch.from_numpy(np.load(rpc("load", name=name, original=False), allow_pickle=False))


def load_original(name):
    return torch.from_numpy(np.load(rpc("load", name=name, original=True), allow_pickle=False))


def save_edit(name, tensor, reason):
    array = np.asarray(torch.as_tensor(tensor).detach().cpu().float(), dtype="<f4")
    if array.nbytes > 64 << 20 or not np.isfinite(array).all():
        raise ValueError("An edit must be finite and at most 64 MiB")
    return rpc(
        "save_edit",
        name=name,
        shape=list(array.shape),
        reason=reason,
        data=base64.b64encode(array.tobytes()).decode("ascii"),
    )


def drop_edit(name):
    return rpc("drop_edit", name=name)


def edited():
    return rpc("edited")


def load_probe(probe_id):
    with np.load(rpc("probe", probe_id=probe_id), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_evaluation(evaluation_id):
    return rpc("evaluation", evaluation_id=evaluation_id)


def save_note(name, text):
    return rpc("save_note", name=name, text=text)


def read_note(name):
    return rpc("read_note", name=name)


def save_array(name, value):
    array = np.asarray(value, dtype="<f4")
    if array.nbytes > 32 << 20 or not np.isfinite(array).all():
        raise ValueError("Analysis array must be finite and at most 32 MiB")
    return rpc(
        "save_array",
        name=name,
        shape=list(array.shape),
        data=base64.b64encode(array.tobytes()).decode("ascii"),
    )


def load_array(name):
    return np.load(rpc("load_array", name=name), allow_pickle=False)


class BoundedOutput(io.TextIOBase):
    def __init__(self):
        self.parts, self.length = [], 0

    def write(self, text):
        remaining = max(0, 10000 - self.length)
        self.parts.append(text[:remaining])
        self.length += min(len(text), remaining)
        return len(text)

    def value(self):
        return "".join(self.parts)


def restrict_processes(event, arguments):
    if event in ("os.fork", "os.forkpty", "os.exec", "os.posix_spawn", "subprocess.Popen"):
        raise PermissionError("Child processes are not part of the numerical protocol")


sys.addaudithook(restrict_processes)
with open(sys.argv[1] if len(sys.argv) > 1 else "/inputs/catalog.json") as stream:
    catalog = json.load(stream)
namespace = {
    "__builtins__": __builtins__,
    "np": np,
    "torch": torch,
    "math": math,
    "NAMES": list(catalog["weights"]),
    "SHAPES": catalog["weights"],
    "CASES": catalog["cases"],
    "load": load,
    "load_original": load_original,
    "save_edit": save_edit,
    "drop_edit": drop_edit,
    "edited": edited,
    "load_probe": load_probe,
    "load_evaluation": load_evaluation,
    "save_note": save_note,
    "read_note": read_note,
    "save_array": save_array,
    "load_array": load_array,
}
send({"type": "ready", "cpu_only": torch.version.cuda is None})
for line in sys.stdin:
    request = json.loads(line)
    if request.get("type") == "update_cases":
        cases = request["cases"]
        if not isinstance(cases, dict):
            send({"type": "cases_updated", "ok": False})
            continue
        current = namespace.get("CASES")
        if not isinstance(current, dict):
            current = {}
        current.clear()
        current.update(cases)
        namespace["CASES"] = current
        send({"type": "cases_updated", "ok": True})
        continue
    output = BoundedOutput()
    try:
        tree = ast.parse(request["code"], mode="exec")
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<numerical-analysis>", "exec"), namespace)
            if last:
                expression = ast.Expression(last.value)
                value = eval(compile(expression, "<numerical-analysis>", "eval"), namespace)
                if value is not None:
                    print(repr(value))
        send({"type": "result", "ok": True, "output": output.value()})
    except BaseException:
        send(
            {
                "type": "result",
                "ok": False,
                "output": output.value(),
                "error": traceback.format_exc(limit=5)[-4000:],
            }
        )
