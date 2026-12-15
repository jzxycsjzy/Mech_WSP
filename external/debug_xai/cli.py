"""Offline CLI; --help needs only the Python standard library."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _text(value: str | None, path: Path | None) -> str:
    if path is not None:
        with path.open(encoding="utf-8", newline="") as stream:
            return stream.read()
    return value if value is not None else ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Import the offline backend without loading weights.")
    run = commands.add_parser(
        "attribute", help="Export input relevance and the complete residual-token graph."
    )
    run.add_argument(
        "--model", type=Path, required=True, help="Local dense Qwen3 safetensors directory."
    )
    prompt = run.add_mutually_exclusive_group(required=True)
    prompt.add_argument(
        "--prompt", help="Exact already-formatted context; no chat templating is applied."
    )
    prompt.add_argument(
        "--prompt-file", type=Path, help="UTF-8 formatted context, read without stripping."
    )
    prefix = run.add_mutually_exclusive_group()
    prefix.add_argument(
        "--error-prefix", help="Exact generated prefix BEFORE the token being attributed."
    )
    prefix.add_argument("--error-prefix-file", type=Path)
    run.add_argument(
        "--target-token", required=True, help="Exact decoded single-token text, including spaces."
    )
    run.add_argument(
        "--contrast-token", help="Optional exact decoded single-token text to subtract."
    )
    run.add_argument(
        "--device",
        default="cpu",
        help="cpu (default), cuda, or cuda:N. No automatic GPU selection.",
    )
    run.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    run.add_argument("--graph-granularity", choices=("block", "subblock"), default="block")
    run.add_argument(
        "--chunk-size", type=_positive_int, default=1, help="Target rows per reconstruction batch."
    )
    run.add_argument(
        "--threads",
        type=_positive_int,
        default=1,
        help="PyTorch CPU intra-op threads for this process.",
    )
    run.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=512,
        help="Refuse longer contexts; never truncate.",
    )
    run.add_argument(
        "--output-dir", type=Path, help="New directory; existing directories are never overwritten."
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config/tokenizer only; do not load weights or write output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "attribute" and not args.dry_run and args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is set")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from . import adapter

            if args.command == "check":
                result = adapter.check_imports()
            else:
                request = adapter.Request(
                    model=args.model,
                    prompt=_text(args.prompt, args.prompt_file),
                    error_prefix=_text(args.error_prefix, args.error_prefix_file),
                    target_token=args.target_token,
                    contrast_token=args.contrast_token,
                    device=args.device,
                    dtype=args.dtype,
                    granularity=args.graph_granularity,
                    chunk_size=args.chunk_size,
                    threads=args.threads,
                    max_tokens=args.max_tokens,
                )
                result = adapter.attribute(
                    request, output_dir=args.output_dir, dry_run=args.dry_run
                )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"Debug-XAI failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
