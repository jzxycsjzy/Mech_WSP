"""Common direct-weight editor; methods differ in evidence, not the write interface."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .io import append_jsonl, file_hash, write_json
from .research import ResearchTools
from .tools import INTEGER, STRING, _function
from .weights import tensor_hash

PROFILE = "mechanism_v1"
METHODS = {
    "astra": {"get_case", "inspect_activations", "probe_context", "diagnose_contexts"},
    "classic": {"inspect_attribution", "read_attribution_file", "query_region"},
    "middlefirst": {"inspect_attribution", "read_attribution_file", "query_region"},
    "neurotrace": {"neurotrace_trace", "neurotrace_ablate"},
}
EDITABLE = re.compile(r"model\.layers\.\d+\.(mlp\.down_proj|self_attn\.o_proj)\.weight")
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,48}")


def fingerprint(weights):
    names = sorted(weights.changed_names())
    if not names:
        return "parent"
    hashes = {name: tensor_hash(weights._tensor(name)) for name in names}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def install(tools, method, root=None):
    """Works with native sessions and preserved experiment-specific diagnostic toolboxes."""
    expected = METHODS[method]
    weights = tools.weights
    root = Path(root or weights.root) / "formulas"
    root.mkdir(exist_ok=True, parents=True)
    evidence, measured, observed = {}, {"parent"}, {}
    tool_calls = 0
    plans = {}
    evaluator = tools.functions["evaluate_cases"]
    removed = {
        "edit_weight",
        "project_out",
        "rank_one_update",
        "scale_mlp_column",
        "scale_head",
        "directional_edit",
    }
    for k in removed:
        tools.functions.pop(k, None)
    tools.schemas = [s for s in tools.schemas if s["function"]["name"] not in removed]
    rpc = tools.workspace._rpc

    def analysis_rpc(request):
        if request["action"] in {"save_edit", "drop_edit"}:
            raise ValueError("Use save_array, declare_patch and write_dose for numerical writes")
        return rpc(request)

    tools.workspace._rpc = analysis_rpc

    def wrap_evidence(name, fn):
        def capture(**kwargs):
            nonlocal tool_calls
            result = fn(**kwargs)
            tool_calls += 1
            ref = f"E{tool_calls:04}"
            evidence[ref] = dict(tool=name, revision=weights.revision)
            append_jsonl(root / "evidence.jsonl", dict(ref=ref, **evidence[ref]))
            return (
                {**result, "mechanism_evidence_ref": ref}
                if isinstance(result, dict)
                else {"result": result, "mechanism_evidence_ref": ref}
            )

        return capture

    for key in expected.intersection(tools.functions):
        tools.functions[key] = wrap_evidence(key, tools.functions[key])

    def evaluate(**args):
        state = fingerprint(weights)
        if state != "parent" and observed == {} and args["variant"] != "both":
            raise ValueError("Use variant=both for the first candidate; pair the same prompts")
        out = evaluator(**args)
        if "edited" in out:
            measured.add(state)
            ck = out.get("candidate_tracking", {}).get("snapshot_checkpoint")
            if not ck and state != "parent" and state not in observed:
                ck = "mechanism_" + state[:20]
                weights.checkpoint(ck)
            if ck:
                observed[state] = ck
            append_jsonl(
                root / "measurements.jsonl",
                dict(
                    state=state,
                    variant=args["variant"],
                    cases=args["case_ids"],
                    revision=weights.revision,
                    evaluation=out.get("evaluation_id"),
                    checkpoint=ck,
                ),
            )
        return out

    tools.functions["evaluate_cases"] = evaluate

    def declare_patch(
        patch_id,
        name,
        columns,
        delta_array,
        doses,
        hypothesis,
        alternative,
        prediction,
        falsifier,
        preservation,
        evidence_refs,
    ):
        if not isinstance(patch_id, str) or not SAFE_ID.fullmatch(patch_id):
            raise ValueError("Supply a short unique patch ID")
        if (root / patch_id).exists() or not EDITABLE.fullmatch(name):
            raise ValueError("Occupied ID or unsupported projection matrix")
        shape = weights.architecture[name]["shape"]
        if (
            len(shape) != 2
            or not isinstance(columns, list)
            or not 1 <= len(columns) <= 128
            or any(type(i) is not int or not 0 <= i < shape[1] for i in columns)
            or len(set(columns)) != len(columns)
            or len(columns) * shape[0] > weights.limits.max_edit_elements
        ):
            raise ValueError("Use up to 128 distinct in-range columns within the element budget")
        if (
            not evidence_refs
            or any(r not in evidence for r in evidence_refs)
            or not any(evidence[r]["revision"] == weights.revision for r in evidence_refs)
        ):
            raise ValueError(
                "Cite an E-reference from an authorized evidence call on this revision"
            )
        if method == "middlefirst" and not any(
            e.get("region") == "middle" for e in getattr(tools, "_mechanism_region_queries", [])
        ):
            raise ValueError("Query middle-layer evidence before committing a middle-first plan")
        if any(
            not isinstance(s, str) or not s.strip()
            for s in (hypothesis, alternative, prediction, falsifier, preservation)
        ):
            raise ValueError("Supply a falsifiable mechanism, alternative and protected behaviors")
        if (
            not isinstance(doses, list)
            or not 2 <= len(doses) <= 5
            or any(
                type(d) not in (int, float) or not math.isfinite(d) or not 0 < abs(d) <= 8
                for d in doses
            )
            or len({abs(d) for d in doses}) < 2
        ):
            raise ValueError("Predeclare two distinct nonzero magnitudes, with |dose| <= 8")
        parent = fingerprint(weights)
        if parent not in measured:
            raise ValueError("Start a patch from a measured checkpoint or the original parent")
        path = tools.workspace.inputs / f"analysis_{tools.workspace._name(delta_array)}.npy"
        delta = np.load(path, allow_pickle=False)
        if (
            delta.shape != (shape[0], len(columns))
            or delta.dtype != np.float32
            or not np.isfinite(delta).all()
            or not np.any(delta)
        ):
            raise ValueError("Need a finite nonzero float32 [output_width,len(columns)] delta")
        dest = root / patch_id
        dest.mkdir()
        np.save(dest / "delta.npy", delta, allow_pickle=False)
        p = dict(
            id=patch_id,
            method=method,
            parent=parent,
            checkpoint=observed.get(parent),
            name=name,
            columns=list(columns),
            doses=list(doses),
            delta_sha256=file_hash(dest / "delta.npy"),
            hypothesis=hypothesis,
            alternative=alternative,
            prediction=prediction,
            falsifier=falsifier,
            preservation=preservation,
            evidence_refs=list(evidence_refs),
        )
        write_json(dest / "plan.json", p)
        plans[patch_id] = p
        return {k: p[k] for k in ("id", "parent", "checkpoint", "doses", "delta_sha256")}

    @torch.no_grad()
    def write_dose(patch_id, dose):
        p = plans[patch_id]
        if type(dose) not in (float, int) or dose not in p["doses"]:
            raise ValueError("Undeclared dose")
        if fingerprint(weights) != p["parent"]:
            raise ValueError(
                f"Reset or restore the declared parent: {p['checkpoint'] or 'original'}"
            )
        path = root / patch_id / "delta.npy"
        if file_hash(path) != p["delta_sha256"]:
            raise ValueError("Frozen delta changed")
        w = weights._tensor(p["name"])
        idx = (slice(None), p["columns"])
        delta = torch.from_numpy(np.load(path, allow_pickle=False)).to(w.device)
        repair_budget = getattr(tools, "repair_budget", None)
        if repair_budget is not None:
            repair_budget.charge("write")
        ev = weights._commit(
            p["name"], idx, w[idx].float() + delta * dose, p["hypothesis"], "explicit_patch"
        )
        if not ev["changed_elements"]:
            raise ValueError("No representable write")
        write = dict(
            patch=patch_id,
            dose=dose,
            parent=p["parent"],
            delta_sha256=p["delta_sha256"],
            after=fingerprint(weights),
            result=ev,
        )
        append_jsonl(root / "writes.jsonl", write)
        return write

    if method == "middlefirst":
        tools._mechanism_region_queries = []
        query = tools.functions["query_region"]

        def region(**args):
            out = query(**args)
            tools._mechanism_region_queries.append(args)
            return out

        tools.functions["query_region"] = region
    for key, fn, description, props in (
        (
            "declare_patch",
            declare_patch,
            "Freeze a numerical update and its falsifiable test.",
            dict(
                patch_id=STRING,
                name=STRING,
                columns={"type": "array", "items": INTEGER},
                delta_array=STRING,
                doses={"type": "array", "items": {"type": "number"}},
                hypothesis=STRING,
                alternative=STRING,
                prediction=STRING,
                falsifier=STRING,
                preservation=STRING,
                evidence_refs={"type": "array", "items": STRING},
            ),
        ),
        (
            "write_dose",
            write_dose,
            "Write the declared update at one strength from its exact parent.",
            dict(patch_id=STRING, dose={"type": "number"}),
        ),
    ):
        tools.functions[key] = fn
        tools.schemas.append(_function(key, description, props, list(props)))
    for item in tools.schemas:
        fn = item["function"]
        if fn["name"] == "python":
            fn["description"] = (
                "Use CPU np/torch and save_array for your delta; write via write_dose."
            )


class MechanismTools(ResearchTools):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        install(self, "classic" if self.attribution_files else "astra")
