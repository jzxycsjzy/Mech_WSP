"""Persist independent-case results and run attribution retries in isolated processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .config import load_config
from .io import file_hash, write_json


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _record(path: Path, case_id: str) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 1 or rows[0]["case_id"] != case_id:
        raise ValueError(f"Expected one record for case {case_id}: {path}")
    return rows[0]


def completed_run(directory: Path) -> Path | None:
    runs = [
        path.parent
        for path in directory.glob("*/summary.json")
        if _json(path.parent / "manifest.json")["status"] == "completed"
    ]
    if len(runs) > 1:
        raise ValueError(f"Ambiguous completed experiments: {directory}")
    return runs[0] if runs else None


def describe_run(run: Path, case_id: str) -> dict:
    summary = _json(run / "summary.json")
    baseline = _record(run / "baseline.jsonl", case_id)
    final = _record(run / "final.jsonl", case_id)
    repaired = not baseline["score"]["strict_prompt"] and final["score"]["strict_prompt"]
    if repaired and not summary["accepted"]:
        raise ValueError("An editing repair must have been accepted by the host")
    explanation = (summary.get("editor") or {}).get("summary")
    if explanation:
        try:
            explanation = json.loads(explanation)
        except json.JSONDecodeError:
            pass
    ever_strict_pass = final["score"]["strict_prompt"]
    transcript = run / "agent.jsonl"
    if transcript.exists():
        with transcript.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("event") == "tool_result" and event.get("name") == "evaluate_cases":
                    payload = event["result"].get("result", {})
                    for row in payload.get("edited", {}).get("records", []):
                        if row["case_id"] == case_id and row["score"]["strict_prompt"]:
                            ever_strict_pass = True
    generation = final["generation"]
    return {
        "run_dir": str(run.resolve()),
        "baseline_strict": baseline["score"]["strict_prompt"],
        "strict": final["score"]["strict_prompt"],
        "loose": final["score"]["loose_prompt"],
        "repaired": repaired,
        "ever_strict_pass": ever_strict_pass,
        "final_edited_weights": summary.get("edited_weights", []),
        "tokens": generation["generated_tokens"],
        "finish_reason": generation["finish_reason"],
        "editor": explanation,
        "tool_calls": (summary.get("editor") or {}).get("tool_calls", 0),
        "forward_passes": (summary.get("editor") or {}).get("forward_passes", 0),
    }


def quality_rejection(root: Path, case_id: str, phase: str, run: Path) -> dict | None:
    path = root / "quality_rejections.json"
    if not path.exists():
        return None
    reviews = _json(path)
    for reviewed_case, phases in reviews.items():
        if not isinstance(phases, dict) or set(phases) - {"no_xai", "with_xai"}:
            raise ValueError(f"Invalid quality review phase mapping: {reviewed_case}")
    review = reviews.get(case_id, {}).get(phase)
    if review is None:
        return None
    if Path(review["run_dir"]).resolve() != run.resolve() or not review.get("reason"):
        raise ValueError(f"Quality rejection must identify the exact reviewed run: {case_id}")
    return review


def collect(root: Path) -> dict:
    protocol = _json(root / "protocol.json")
    baseline_run = completed_run(root / "baseline")
    baseline = {}
    if baseline_run:
        baseline = {
            row["case_id"]: row
            for row in map(json.loads, (baseline_run / "baseline.jsonl").read_text().splitlines())
        }
    rows = []
    for case_id in protocol["case_ids"]:
        reused = protocol.get("reused_runs", {}).get(case_id)
        no_run = Path(reused) if reused else completed_run(root / "no_xai" / case_id)
        xai_run = completed_run(root / "with_xai" / case_id)
        no_xai = describe_run(no_run, case_id) if no_run else None
        with_xai = describe_run(xai_run, case_id) if xai_run else None
        for phase, run, arm in (("no_xai", no_run, no_xai), ("with_xai", xai_run, with_xai)):
            if arm:
                arm["quality_rejection"] = quality_rejection(root, case_id, phase, run)
                arm["quality_screened_repair"] = arm["repaired"] and not arm["quality_rejection"]
        if with_xai and (not no_xai or (no_xai["strict"] and not no_xai["quality_rejection"])):
            raise ValueError(f"Attribution retry requires a failed no-XAI case: {case_id}")
        if case_id in baseline:
            for run in (no_run, xai_run):
                if run and _record(run / "baseline.jsonl", case_id) != baseline[case_id]:
                    raise ValueError(f"Original baseline differs in case {case_id}: {run}")
        if no_run and xai_run:
            if _record(no_run / "baseline.jsonl", case_id) != _record(
                xai_run / "baseline.jsonl", case_id
            ):
                raise ValueError(f"Retry did not start from the same baseline: {case_id}")
        rows.append(
            {
                "case_id": case_id,
                "baseline_strict": baseline.get(case_id, {}).get("score", {}).get("strict_prompt"),
                "no_xai": no_xai,
                "with_xai": with_xai,
            }
        )
    counts = {
        "cases": len(rows),
        "baseline_completed": len(baseline),
        "baseline_pass": sum(row["baseline_strict"] is True for row in rows),
        "no_xai_repaired": sum(bool((row["no_xai"] or {}).get("repaired")) for row in rows),
        "no_xai_failed": sum(
            bool(row["no_xai"])
            and not row["no_xai"]["baseline_strict"]
            and not row["no_xai"]["strict"]
            for row in rows
        ),
        "with_xai_repaired": sum(bool((row["with_xai"] or {}).get("repaired")) for row in rows),
        "with_xai_failed": sum(
            bool(row["with_xai"]) and not row["with_xai"]["strict"] for row in rows
        ),
        "no_xai_search_pass": sum(
            bool(row["no_xai"])
            and not row["no_xai"]["baseline_strict"]
            and row["no_xai"]["ever_strict_pass"]
            for row in rows
        ),
        "with_xai_search_pass": sum(
            bool(row["with_xai"]) and row["with_xai"]["ever_strict_pass"] for row in rows
        ),
    }
    for phase in ("no_xai", "with_xai"):
        counts[f"{phase}_quality_rejected"] = sum(
            bool(row[phase]) and row[phase]["repaired"] and bool(row[phase]["quality_rejection"])
            for row in rows
        )
        counts[f"{phase}_quality_screened_repaired"] = sum(
            bool(row[phase]) and row[phase]["quality_screened_repair"] for row in rows
        )
    counts["with_xai_additional_strict_repaired"] = sum(
        bool(row["with_xai"]) and row["with_xai"]["repaired"] and not row["no_xai"]["strict"]
        for row in rows
    )
    for metric, field in (
        ("combined_strict_repaired", "repaired"),
        ("combined_quality_screened_repaired", "quality_screened_repair"),
    ):
        counts[metric] = sum(
            any(bool(row[phase]) and row[phase][field] for phase in ("no_xai", "with_xai"))
            for row in rows
        )
    result = {
        "counts": counts,
        "cases": rows,
        "baseline_run": str(baseline_run) if baseline_run else None,
        "metric_definition": (
            "repaired means an original strict failure became a retained host-accepted "
            "strict pass, not verified semantic or full-prompt compliance. Search passes "
            "include discarded candidates. Quality rejection in editor prose does not "
            "override the host's score-based acceptance of submitted weights. Explicit "
            "run-bound quality_rejections.json reviews are counted separately and permit "
            "a retry of a degenerate strict pass. Quality-screened means not explicitly "
            "rejected, not independently established full-prompt compliance. Combined "
            "counts are per-case unions; a repeated strict pass after a quality rejection "
            "is not an additional strict repair."
        ),
    }
    write_json(root / "results.json", result)
    return result


def attribute(root: Path, case_id: str, request_file: Path | None = None) -> dict:
    from transformers import AutoTokenizer

    run = completed_run(root / "no_xai" / case_id)
    if run is None:
        raise ValueError("The no-attribution experiment must finish first")
    result = describe_run(run, case_id)
    if result["strict"] and not quality_rejection(root, case_id, "no_xai", run):
        raise ValueError("Attribution retry is only for failed cases")
    explanation = result["editor"]
    if request_file:
        request = _json(request_file)
    elif isinstance(explanation, dict) and explanation.get("attribution_request"):
        request = explanation["attribution_request"]
    else:
        raise ValueError("Editor must supply a structured attribution_request")
    cfg = load_config(run / "config.json")
    baseline = _record(run / "baseline.jsonl", case_id)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name_or_path, local_files_only=True)
    prefix, target = request["error_prefix"], request["target_token"]
    response = baseline["generation"]["raw_response"]
    eos_target = (
        target == tokenizer.eos_token
        and prefix == response
        and baseline["generation"]["finish_reason"] == "eos"
    )
    if not response.startswith(prefix + target) and not eos_target:
        raise ValueError("Target must immediately follow an exact original-response prefix")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": baseline["input"]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=cfg.generation.enable_thinking,
    )
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    for text in (target, request.get("contrast_token")):
        if text is not None:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != text:
                raise ValueError("Target and contrast must round-trip as exact single tokens")
    context_ids = tokenizer.encode(prompt + prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + response, add_special_tokens=False)
    if full_ids[: len(context_ids)] != context_ids:
        raise ValueError("Prefix does not end at a token boundary in the original response")
    if not eos_target and full_ids[len(context_ids) : len(context_ids) + 1] != target_ids:
        raise ValueError("Target is not the next token in the original response encoding")
    inputs = root / "attribution_inputs" / case_id
    inputs.mkdir(parents=True, exist_ok=False)
    (inputs / "prompt.txt").write_text(prompt, encoding="utf-8")
    (inputs / "prefix.txt").write_text(prefix, encoding="utf-8")
    write_json(inputs / "selection.json", {"baseline_run": str(run), **request})
    output = root / "attributions" / case_id
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[2] / "external/debug_xai/run.py"),
        "attribute",
        "--model",
        cfg.model.name_or_path,
        "--prompt-file",
        str(inputs / "prompt.txt"),
        "--error-prefix-file",
        str(inputs / "prefix.txt"),
        "--target-token",
        target,
        "--device",
        "cpu",
        "--dtype",
        cfg.model.dtype,
        "--threads",
        "4",
        "--chunk-size",
        "4",
        "--graph-granularity",
        "block",
        "--max-tokens",
        "512",
        "--output-dir",
        str(output),
    ]
    if request.get("contrast_token") is not None:
        command.extend(["--contrast-token", request["contrast_token"]])
    write_json(inputs / "command.json", command)
    print(f"ATTRIBUTION_START case={case_id} output={output}", flush=True)
    with (inputs / "process.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    manifest = _json(output / "manifest.json")
    if manifest["status"] != "complete" or not manifest["finite_values"]:
        raise ValueError("Attribution did not complete")
    for name in ("request.json", "input_attribution.json", "attribution_graph.json"):
        if file_hash(output / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Attribution output checksum mismatch: {name}")
    graph = output / "attribution_graph.json"
    write_json(
        output / "index.json",
        {
            case_id: {
                "case_fingerprint": baseline["case_fingerprint"],
                "raw_response": response,
                "graph": graph.name,
            }
        },
    )
    config = cfg.to_dict()
    config["output_root"] = str(root / "with_xai" / case_id)
    config["attribution"] = {
        "mode": "artifacts",
        "artifact_dir": str(output),
        "include_images": False,
    }
    write_json(root / "configs" / f"{case_id}_with_xai.json", config)
    return {"case_id": case_id, "graph": str(graph), "graph_sha256": file_hash(graph)}


def verify(root: Path, case_id: str) -> dict:
    row = next(row for row in collect(root)["cases"] if row["case_id"] == case_id)
    arm = row["with_xai"] if (row["with_xai"] or {}).get("repaired") else row["no_xai"]
    if not arm or not arm["repaired"]:
        raise ValueError("Checkpoint verification requires a retained repair")
    run = Path(arm["run_dir"])
    output = root / "verification" / case_id
    config_name = case_id
    if arm is row["with_xai"] and (row["no_xai"] or {}).get("repaired"):
        output /= "with_xai"
        config_name += "_with_xai"
    verification_run = completed_run(output)
    if verification_run is None:
        config = _json(run / "config.json")
        config["output_root"] = str(output)
        config_file = root / "verification_configs" / f"{config_name}.json"
        write_json(config_file, config)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "process.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lrp_editing.cli",
                    "evaluate",
                    "--config",
                    str(config_file),
                    "--checkpoint",
                    str(run / "checkpoints/final"),
                    "--case-id",
                    case_id,
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        verification_run = completed_run(output)
    if verification_run is None:
        raise ValueError("Fresh-process checkpoint evaluation did not complete")
    for filename in ("baseline.jsonl", "candidate.jsonl", "final.jsonl"):
        expected = "baseline.jsonl" if filename == "baseline.jsonl" else "final.jsonl"
        if _record(run / expected, case_id) != _record(verification_run / filename, case_id):
            raise ValueError(f"Fresh-process record mismatch: {case_id}/{filename}")
    result = {
        "fresh_process_run_dir": str(verification_run.resolve()),
        "records_identical": True,
    }
    write_json(run / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "attribute", "verify"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--request-file", type=Path)
    args = parser.parse_args()
    if args.command != "collect" and not args.case_id:
        parser.error("--case-id is required for attribute or verify")
    root = args.root.resolve()
    if args.command == "collect":
        result = collect(root)
    elif args.command == "attribute":
        result = attribute(root, args.case_id, args.request_file)
    else:
        result = verify(root, args.case_id)
    print(json.dumps(result.get("counts", result), indent=2))


if __name__ == "__main__":
    main()
