import argparse
import json
import sys
from pathlib import Path

from openai import OpenAIError

from .bootstrap import prepare_ifeval
from .config import load_config
from .pipeline import Pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Weight-only model editing on immutable IFEval cases"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-ifeval", "baseline", "run", "case", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "prepare-ifeval":
            command.add_argument("--skip-nltk", action="store_true")
        elif name == "case":
            command.add_argument("--case-id", required=True)
            command.add_argument("--edit", action="store_true")
        else:
            command.add_argument("--case-id", action="append", dest="case_ids")
        if name == "evaluate":
            command.add_argument("--checkpoint", type=Path, required=True)
    smoke = commands.add_parser(
        "smoke", help="Synthetic offline end-to-end check, not a model benchmark"
    )
    smoke.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/smoke"),
    )
    evolution = commands.add_parser(
        "evolution", help="Prepare/check, extend or run the AutoSaddler workflow"
    )
    evolution.add_argument("action", choices=("prepare", "check", "run", "extend"))
    evolution.add_argument("--config", type=Path, required=True)
    evolution.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.command == "evolution":
            from .evolution.runner import execute

            result = execute(args.config, action=args.action, run_id=args.run_id)
        elif args.command == "smoke":
            from .smoke import run_smoke

            result = run_smoke(args.output_root)
        else:
            config = load_config(args.config)
            if args.command == "prepare-ifeval":
                result = prepare_ifeval(config, download_nltk=not args.skip_nltk)
            else:
                edit = args.command == "run" or (args.command == "case" and args.edit)
                ids = [args.case_id] if args.command == "case" else args.case_ids
                result = Pipeline(config).run(
                    edit=edit, case_ids=ids, checkpoint=getattr(args, "checkpoint", None)
                )
        print(json.dumps(result, indent=4, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, LookupError, OpenAIError) as error:
        print(f"lrp-edit: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
