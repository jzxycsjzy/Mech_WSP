#!/usr/bin/env python3
"""Rebuild pinned public assets under this checkout's ignored temp directory.

No model is loaded. Model download is opt-in. Existing mismatched files are
rejected, not silently replaced. The standard library suffices without --model.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
NLTK_DIRECTORIES = ("nltk", "nltk/tokenizers", "nltk/tokenizers/punkt_tab",
                    "nltk/tokenizers/punkt_tab/english")


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def inside(root: Path, value: str | Path, *, under: str | None = None) -> Path:
    resolved_root = root.resolve()
    path = (resolved_root / value).resolve()
    boundary = (resolved_root / under).resolve() if under else resolved_root
    if not boundary.is_relative_to(resolved_root) or not path.is_relative_to(boundary):
        raise ValueError(f"Path must remain within {boundary}: {value}")
    return path


def load_lock(root: Path = ROOT) -> dict:
    return json.loads((root / "experiments/protocols/assets.lock.json").read_text())


def check_writable_tree(root: Path, folder: Path) -> None:
    """Reject existing output symlinks that would redirect later writes outside temp/."""
    inside(root, folder, under="temp")
    if folder.exists():
        for path in folder.rglob("*"):
            if path.is_symlink():
                inside(root, path, under="temp")


def check_file(path: Path, expected: str) -> None:
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or mismatched immutable asset: {path}")


def put_exact(path: Path, raw: bytes) -> None:
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing asset differs; use a new asset directory: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)


def cache_environment(root: Path, *, create: bool) -> dict[str, str]:
    base = inside(root, "temp/asset_cache", under="temp")
    if create:
        check_writable_tree(root, base)
    values = {
        "HF_HOME": str(base / "huggingface"),
        "HF_HUB_CACHE": str(base / "huggingface/hub"),
        "HUGGINGFACE_HUB_CACHE": str(base / "huggingface/hub"),
        "HF_XET_CACHE": str(base / "huggingface/xet"),
        "XDG_CACHE_HOME": str(base / "xdg"),
        "TORCH_HOME": str(base / "torch"),
        "CUDA_CACHE_PATH": str(base / "cuda"),
        "TRITON_CACHE_DIR": str(base / "triton"),
        "VLLM_CACHE_ROOT": str(base / "vllm"),
        "VLLM_CONFIG_ROOT": str(base / "vllm_config"),
        "TMPDIR": str(base / "tmp"),
        "TMP": str(base / "tmp"),
        "TEMP": str(base / "tmp"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    os.environ.update(values)
    if create:
        for name in set(values.values()) - {"1"}:
            Path(name).mkdir(parents=True, exist_ok=True)
    return values


def validate_assets(assets: Path, lock: dict, *, model_dir: Path | None = None) -> dict:
    dataset = assets / "ifeval/input_data.jsonl"
    check_file(dataset, lock["ifeval"]["sha256"])
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 541 or len({str(row["key"]) for row in rows}) != 541:
        raise ValueError("Pinned IFEval must contain 541 unique cases")
    evaluator = assets / "ifeval/official"
    for relative, digest in lock["checker"]["files"].items():
        check_file(evaluator / relative, digest)
    provenance = json.loads((evaluator / "provenance.json").read_text())
    provenance_files = {name.replace("\\", "/"): digest
                        for name, digest in provenance["files"].items()}
    if (provenance["revision"] != lock["checker"]["revision"]
            or provenance_files != lock["checker"]["files"]):
        raise ValueError("Official checker provenance differs from the lock")
    for member, digest in lock["nltk"]["english_files"].items():
        check_file(assets / "nltk/tokenizers" / member, digest)
    if os.name == "posix":
        nltk_paths = [assets / folder for folder in NLTK_DIRECTORIES]
        nltk_paths.extend(assets / "nltk/tokenizers" / member
                          for member in lock["nltk"]["english_files"])
        for path in nltk_paths:
            if path.stat().st_mode & 0o022:
                raise ValueError(f"NLTK asset is group/world writable and unusable: {path}. "
                                 "Rerun prepare_assets without --check-only to fix its permissions.")
    if model_dir is not None:
        for filename, record in lock["model"]["files"].items():
            check_file(model_dir / filename, record["sha256"])
    return {"dataset_cases": 541, "dataset_sha256": lock["ifeval"]["sha256"],
            "official_checker_revision": lock["checker"]["revision"],
            "nltk_english_files": 4, "base_model_verified": model_dir is not None}


def download_nltk(assets: Path, lock: dict) -> None:
    record = lock["nltk"]
    archive = assets / "downloads/punkt_tab.zip"
    if archive.exists():
        check_file(archive, record["zip_sha256"])
        raw = archive.read_bytes()
    else:
        with urllib.request.urlopen(record["url"], timeout=60) as response:
            raw = response.read(record["zip_bytes"] + 1)
        if len(raw) != record["zip_bytes"] or hashlib.sha256(raw).hexdigest() != record["zip_sha256"]:
            raise ValueError("NLTK download changed; do not silently update the asset lock")
        put_exact(archive, raw)
    # Read only exact English members; never extract arbitrary archive paths.
    with zipfile.ZipFile(io.BytesIO(raw)) as zipped:
        for member, expected in record["english_files"].items():
            raw_member = zipped.read(member)
            if hashlib.sha256(raw_member).hexdigest() != expected:
                raise ValueError(f"NLTK member checksum mismatch: {member}")
            target = assets / "nltk/tokenizers" / member
            put_exact(target, raw_member)
            target.chmod(0o644)
    for folder in NLTK_DIRECTORIES:
        (assets / folder).chmod(0o755)


def download_model(assets: Path, lock: dict) -> Path:
    spec = lock["model"]
    target = assets / "models/Qwen3-1.7B"
    for name, record in spec["files"].items():
        if (target / name).exists():
            check_file(target / name, record["sha256"])
    if not all((target / name).is_file() for name in spec["files"]):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise RuntimeError("Install huggingface_hub to use --model") from error
        snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"],
                          local_dir=target, cache_dir=os.environ["HF_HUB_CACHE"],
                          allow_patterns=list(spec["files"]) + ["LICENSE", "README.md"],
                          token=False)
    for name, record in spec["files"].items():
        check_file(target / name, record["sha256"])
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", default="temp/assets", help="Must be within repo/temp")
    parser.add_argument("--model", action="store_true", help="Also download pinned Qwen3-1.7B")
    parser.add_argument("--check-only", action="store_true", help="Verify existing files without downloads")
    args = parser.parse_args(argv)
    assets = inside(ROOT, args.assets_dir, under="temp")
    if not args.check_only:
        check_writable_tree(ROOT, assets)
    lock = load_lock()
    cache_environment(ROOT, create=not args.check_only)
    model_dir = assets / "models/Qwen3-1.7B" if args.model else None
    if not args.check_only:
        sys.path.insert(0, str(ROOT / "src"))
        from lrp_editing.bootstrap import IFEVAL_REVISION, prepare_ifeval
        from lrp_editing.config import Config, DataConfig

        if IFEVAL_REVISION != lock["ifeval"]["revision"]:
            raise ValueError("Canonical bootstrap and asset lock revisions differ")
        data = assets / "ifeval/input_data.jsonl"
        if data.exists():
            check_file(data, lock["ifeval"]["sha256"])
        config = Config(data=DataConfig(path=str(data),
            evaluator_root=str(assets / "ifeval/official"), nltk_data=str(assets / "nltk")))
        prepare_ifeval(config, download_nltk=False)
        download_nltk(assets, lock)
        if args.model:
            model_dir = download_model(assets, lock)
    result = validate_assets(assets, lock, model_dir=model_dir)
    result.update(assets_dir=str(assets), model_dir=str(model_dir) if model_dir else None,
                  check_only=args.check_only, model_loaded=False, training_started=False)
    if not args.check_only:
        (assets / "asset_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise SystemExit(f"prepare_assets: {error}") from error
