import json
import urllib.request
from pathlib import Path

from .config import Config
from .data import Dataset
from .io import file_hash, write_json

IFEVAL_REVISION = "0eebfd403ba438bfd14cb70b9b24a7745c997083"
SOURCE_BASE = f"https://raw.githubusercontent.com/google-research/google-research/{IFEVAL_REVISION}"


def _download(url: str, target: Path, verify_existing: bool = False) -> None:
    if target.exists() and not verify_existing:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read(8 * 1024 * 1024 + 1)
    if len(content) > 8 * 1024 * 1024:
        raise ValueError(f"Download exceeds limit: {url}")
    if target.exists():
        if target.read_bytes() != content:
            raise ValueError(f"Existing source differs from the pinned official revision: {target}")
        return
    # Exclusive creation preserves pre-existing local inputs and source files.
    with target.open("xb") as stream:
        stream.write(content)


def prepare_ifeval(config: Config, download_nltk: bool = True) -> dict:
    root = Path(config.data.evaluator_root)
    manifest_path = root / "provenance.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("revision") != IFEVAL_REVISION:
            raise ValueError("Evaluator directory contains another revision; use a new directory")
        for name, digest in previous["files"].items():
            path = root / name
            if not path.is_file() or file_hash(path) != digest:
                raise ValueError(f"Official evaluator file changed: {name}")
    files = (
        "evaluation_lib.py",
        "instructions.py",
        "instructions_registry.py",
        "instructions_util.py",
    )
    for name in files:
        _download(
            f"{SOURCE_BASE}/instruction_following_eval/{name}",
            root / "instruction_following_eval" / name,
            verify_existing=not manifest_path.exists(),
        )
    _download(
        f"{SOURCE_BASE}/LICENSE", root / "LICENSE", verify_existing=not manifest_path.exists()
    )
    data_path = Path(config.data.path)
    _download(f"{SOURCE_BASE}/instruction_following_eval/data/input_data.jsonl", data_path)
    dataset = Dataset.load(data_path)
    provenance = {
        "revision": IFEVAL_REVISION,
        "source": SOURCE_BASE,
        "files": {
            str(path.relative_to(root)): file_hash(path)
            for path in [root / "instruction_following_eval" / name for name in files]
            + [root / "LICENSE"]
        },
    }
    write_json(manifest_path, provenance)
    if download_nltk:
        import nltk

        Path(config.data.nltk_data).mkdir(parents=True, mode=0o700, exist_ok=True)
        for name in ("punkt_tab",):
            if not nltk.download(name, download_dir=config.data.nltk_data, quiet=True):
                raise RuntimeError(f"Could not download NLTK resource: {name}")
    return {
        "cases": len(dataset.cases),
        "dataset": str(data_path),
        "dataset_sha256": dataset.fingerprint,
        "evaluator": str(root),
        "revision": IFEVAL_REVISION,
    }
