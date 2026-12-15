"""Replay a frozen sparse LRP recipe and equal-sized controls without new search."""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from lrp_editing.agent import EditorResult
from lrp_editing.config import load_config
from lrp_editing.io import append_jsonl, file_hash, write_json
from lrp_editing.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "transfer_study"
SOURCE = ROOT / "context_study/arms/projection_packet/1001/20261108T210605Z-ca524616"
PARAMETER = "model.layers.27.mlp.down_proj.weight"
CASES = ["1508", "3256"]


def load(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def prepare():
    context = load(ROOT / "context_study/protocol.json")
    activations = ROOT / "projections/1001/context_activations.npz"
    with np.load(activations, allow_pickle=False) as arrays:
        vector = arrays["model.layers.27.mlp.down_proj.last_input"]
        assert vector.shape == (3072,) and np.isfinite(vector).all()
        magnitude = np.argsort(-np.abs(vector), kind="stable")[:4].tolist()
    evaluations = [
        row["result"]["result"]["edited"]["records"][0]
        for row in records(SOURCE / "agent.jsonl")
        if row.get("event") == "tool_result" and row.get("name") == "evaluate_cases"
    ]
    source_record = evaluations[3]
    assert source_record["generation"]["generated_tokens"] == 67
    assert source_record["score"]["strict_prompt"]
    reference = Path(context["reference_baseline"]) / "baseline.jsonl"
    baseline = {row["case_id"]: row for row in records(reference)}
    assert all(not baseline[case]["score"]["strict_prompt"] for case in CASES)
    recipes = {
        "lrp_four": [191, 358, 256, 286],
        "activation_four": magnitude,
        "random_four": np.random.default_rng(0).choice(3072, 4, replace=False).tolist(),
    }
    STUDY.mkdir(exist_ok=False)
    (STUDY / "configs").mkdir()
    (STUDY / "hostlogs").mkdir()
    configs = {}
    for arm, columns in recipes.items():
        assert len(columns) == len(set(columns)) == 4
        assert all(0 <= column < 3072 for column in columns)
        config = copy.deepcopy(load(ROOT / "context_study/configs/1001_none.json"))
        config["data"]["edit_case_ids"] = CASES
        config["editor"].update(
            model="fixed-recipe-no-llm",
            max_failure_cases=2,
            context_probes=False,
            prompt_template="mit_exp8_ifeval",
        )
        config["output_root"] = str(STUDY / "arms" / arm)
        path = STUDY / "configs" / f"{arm}.json"
        write_json(path, config)
        configs[str(path)] = file_hash(path)
    source_model = Path(config["model"]["name_or_path"]) / "model.safetensors"
    protected = [
        source_model,
        Path(config["data"]["path"]),
        SOURCE / "agent.jsonl",
        activations,
        ROOT / "projections/1001/parameter_evidence.json",
        reference,
        Path(__file__),
    ]
    for name in context["engine_hashes"]:
        protected.append(Path(context["engine_snapshot"]) / "lrp_editing" / name)
    protocol = {
        "schema": "lrp-fixed-transfer.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "actor": "Deterministic replay, NOT an additional Astra editing trial.",
        "case_ids": CASES,
        "selection": (
            "The two other poetic prompts forbidding commas in the known 21-case cohort. "
            "1508 also initially lacks the plural keyword and a three-line haiku; "
            "3256 initially fails only the comma checker. This is post-hoc transfer, "
            "not a previously unseen holdout benchmark."
        ),
        "source_case": "1001",
        "source_run": str(SOURCE),
        "source_evaluation_ordinal": 4,
        "source_record": source_record,
        "source_quality": "Comma-free generic verse, rejected as an inadequate Japan itinerary.",
        "parameter": PARAMETER,
        "columns": recipes,
        "scale": 6.0,
        "changed_elements_per_recipe": 4096,
        "control_selection": {
            "activation_four": "Top absolute input activations at the source comma context.",
            "random_four": "numpy.default_rng(0).choice(3072,4,replace=False), drawn once.",
        },
        "search": "No tuning, new attribution, agent invocation or feedback-based branching.",
        "evaluation": (
            "One fresh process per recipe; identical fixed weights on both transfer cases. "
            "Report every candidate, even if the pipeline rejects its checkpoint. "
            "Official strict scores do not establish semantic quality."
        ),
        "engine_snapshot": context["engine_snapshot"],
        "base_fingerprint": load(SOURCE / "manifest.json")["base_fingerprint"],
        "reference_baseline": str(reference),
        "protected_hashes": {str(path): file_hash(path) for path in protected},
        "config_hashes": configs,
    }
    assert protocol["protected_hashes"][str(source_model)] == (
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    )
    write_json(STUDY / "protocol.json", protocol)
    print(json.dumps({"frozen": str(STUDY), "columns": recipes}))


def check_protocol():
    protocol = load(STUDY / "protocol.json")
    for path, digest in (protocol["protected_hashes"] | protocol["config_hashes"]).items():
        assert file_hash(Path(path)) == digest, path
    return protocol


class FixedEditor:
    def __init__(self, protocol, arm):
        self.protocol = protocol
        self.arm = arm

    def run(self, content, tools, transcript):
        append_jsonl(
            transcript,
            {"event": "fixed_recipe", "arm": self.arm, "protocol": str(STUDY / "protocol.json")},
        )
        for column in self.protocol["columns"][self.arm]:
            arguments = {
                "name": self.protocol["parameter"],
                "operation": "scale",
                "values": self.protocol["scale"],
                "selection": [[0, 1024], [column, column + 1]],
                "reason": f"Frozen {self.arm} transfer recipe; no target-case tuning.",
            }
            append_jsonl(
                transcript,
                {"event": "tool_request", "name": "edit_weight", "arguments": arguments},
            )
            result = tools.dispatch("edit_weight", arguments)
            append_jsonl(
                transcript, {"event": "tool_result", "name": "edit_weight", "result": result}
            )
            if not result["ok"]:
                raise RuntimeError(result["error"])
        assert tools.tool_calls == 4 and tools.forward_passes == 0
        return EditorResult(
            "fixed_recipe_no_search",
            json.dumps({"arm": self.arm, "actor": "deterministic replay; no new LLM call"}),
            None,
            tools.tool_calls,
            tools.forward_passes,
        )


def run(arm):
    protocol = check_protocol()
    assert arm in protocol["columns"], arm
    config = load_config(STUDY / "configs" / f"{arm}.json")
    assert not list(Path(config.output_root).glob("*")), "Do not repeat a frozen recipe arm"
    result = Pipeline(config, editor=FixedEditor(protocol, arm)).run(case_ids=CASES)
    run_dir = Path(result["run_dir"])
    assert load(run_dir / "manifest.json")["base_fingerprint"] == protocol["base_fingerprint"]
    reference = {row["case_id"]: row for row in records(protocol["reference_baseline"])}
    assert records(run_dir / "baseline.jsonl") == [reference[case] for case in CASES]
    check_protocol()
    write_json(
        run_dir / "fixed_recipe.json",
        {
            "protocol_sha256": file_hash(STUDY / "protocol.json"),
            "arm": arm,
            "actor": "deterministic replay; no new LLM call",
            "columns": protocol["columns"][arm],
            "scale": protocol["scale"],
        },
    )
    print(json.dumps({key: result[key] for key in ("run_dir", "accepted", "candidate", "final")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--arm", choices=["lrp_four", "activation_four", "random_four"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "prepare":
        prepare()
    else:
        if args.arm is None:
            parser.error("--arm is required for run")
        run(args.arm)


if __name__ == "__main__":
    main()
