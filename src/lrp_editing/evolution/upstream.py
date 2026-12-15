import importlib
import sys
from pathlib import Path


def activate(root):
    if sys.version_info < (3, 12):
        raise RuntimeError("The AutoSaddler integration requires Python 3.12 or newer")
    source = (Path(root) / "src").resolve()
    for name, module in tuple(sys.modules.items()):
        if name == "autosaddler" or name.startswith("autosaddler."):
            filename = getattr(module, "__file__", None)
            if filename and not Path(filename).resolve().is_relative_to(source):
                raise RuntimeError("A different AutoSaddler checkout is already imported")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    try:
        importlib.import_module("autosaddler.v2.core.engine")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the evolution extra with uv sync --extra dev --extra evolution"
        ) from error
