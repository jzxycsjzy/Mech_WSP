"""Explicit server-only Qwen3-1.7B GPU equivalence experiment (not a pytest test)."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from lrp_editing.evolution.online import OnlineAttribution, _graph_lock
from lrp_editing.graph_access import inspect_graph
from lrp_editing.io import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-root", type=Path, required=True,
                        help="Explicit historical artifact copy; this is not a fresh-run test")
    root = parser.parse_args().historical_root.resolve()
    run = root / "runs/qwen17_vllm_lazy_mem_20261208"
    output = run / "preflight/graph_equivalence"
    output.mkdir(parents=True, exist_ok=False)
    model = root / "models/Qwen3-1.7B"
    old = root / "runs/qwen17_middle3_fulltrain_20261207"
    seed_id = "sha256:c851f09a380449b286fdd9c13e5490dd8920095c489fbace218db6400fcdba2e"
    candidate = output / "seed_candidate.json"
    shutil.copyfile(old / "results/epoch1/candidates" / seed_id[7:] / "candidate.json", candidate)
    manifest = json.loads((old / "manifest.json").read_text())
    training_id = str(manifest["splits"]["train"][0])
    dataset = old / "data/input_data.jsonl"
    row = next(row for line in dataset.read_text().splitlines()
               if str((row := json.loads(line))["key"]) == training_id)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
    assert len(ids) > 16
    prefix, target = ids[:16], ids[16]
    contrast = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    if contrast == target:
        contrast = tokenizer.encode(" No", add_special_tokens=False)[0]
    assert contrast != target
    request = {
        "model": str(model), "prompt": tokenizer.decode(prefix, clean_up_tokenization_spaces=False),
        "error_prefix": "", "exact_input_ids": prefix, "target_token": tokenizer.decode([target]),
        "target_token_id": target, "contrast_token_id": contrast,
        "parent_manifest": str(candidate), "blob_root": str(old / "results/epoch1/tensor_blobs"),
        "candidate_id": seed_id, "device": "cuda:0", "dtype": "float32", "granularity": "block",
        "chunk_size": 4, "threads": 4, "max_tokens": 64, "graph_format": "dense_npz",
    }
    online = object.__new__(OnlineAttribution)
    online.root = output
    online.config = {"device": "cuda:0", "max_tokens": 64, "chunk_size": 4, "timeout_seconds": 900,
                     "prebuild_transition_layers": [12, 13, 14], "worker_python": sys.executable}
    online.event = lambda name, **values: print(json.dumps({"event": name, **values}), flush=True)
    full_request = output / "full_request.json"
    full_request.write_text(json.dumps(request))
    full_dir = output / "full"
    started = time.monotonic()
    with _graph_lock() as lock_fd, (output / "full_worker.log").open("w") as log:
        subprocess.run([sys.executable, "-u", "-m", "external.debug_xai.online_worker",
                        "--request", str(full_request), "--output", str(full_dir)],
                       cwd=run / "code", stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=900, pass_fds=(lock_fd,) if lock_fd is not None else ())
    full_seconds = time.monotonic() - started
    full = online.verify_graph(full_dir, seed_id)
    selective_dir = output / "selective"
    selective_dir.mkdir()
    started = time.monotonic()
    selective_dir, selective = online.run_graph(selective_dir, request, full["metadata"]["score"])
    selective_seconds = time.monotonic() - started
    immutable_before = {p.name: file_hash(p) for p in selective_dir.iterdir()}
    started = time.monotonic()
    lazy_path, lazy_transition = online.ensure_transition(selective_dir / "attribution_graph.json", "L27.post")
    lazy_seconds = time.monotonic() - started
    before_attempts = len(list(output.rglob("graph_attempt_*")))
    started = time.monotonic()
    queried = inspect_graph(selective_dir / "attribution_graph.json", view="incoming", node_id="L27.post:15",
                            ensure_transition=online.ensure_transition)
    cache_hit_seconds = time.monotonic() - started
    assert queried["total"] == 16 and queried["transition_status"] == "lazy_cached"
    assert len(list(output.rglob("graph_attempt_*"))) == before_attempts
    assert {p.name: file_hash(p) for p in selective_dir.iterdir()} == immutable_before
    lazy = json.loads(lazy_path.read_text())
    results = {}
    def compare(name, left, right):
        a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
        results[name] = {"exact_equal": bool(np.array_equal(a, b)),
                         "max_abs_error": float(np.max(np.abs(a - b))), "shape": list(a.shape)}
    compare("all_stage_node_relevance", [n["relevance"] for n in full["nodes"]],
            [n["relevance"] for n in selective["nodes"]])
    compare("lazy_all_stage_node_relevance", [n["relevance"] for n in full["nodes"]],
            [n["relevance"] for n in lazy["nodes"]])
    compare("input_relevance", json.loads((full_dir / "input_attribution.json").read_text())["relevance"],
            json.loads((selective_dir / "input_attribution.json").read_text())["relevance"])
    for directory, item in [(selective_dir, item) for item in selective["transitions"]] + [(lazy_path.parent, lazy_transition)]:
        reference = next(t for t in full["transitions"] if t["target"] == item["target"])
        with np.load(full_dir / reference["file"]) as a, np.load(directory / item["file"]) as b:
            compare(item["source"] + "->" + item["target"], a["matrix"], b["matrix"])
    assert len(full["transitions"]) == 28 and len(selective["transitions"]) == 3 and len(lazy["transitions"]) == 1
    proof = {
        "status": "passed", "model": str(model), "dtype": "float32", "device": "cuda:0",
        "candidate_id": seed_id, "training_case_id": training_id, "dataset_sha256": file_hash(dataset),
        "exact_input_ids": prefix, "target_token_id": target, "contrast_token_id": contrast,
        "tolerance": {"rtol": 1e-6, "atol": 1e-6}, "comparisons": results,
        "statistics": {"full": full["statistics"], "selective": selective["statistics"], "lazy": lazy["statistics"]},
        "seconds": {"full": full_seconds, "selective": selective_seconds,
                    "lazy_miss": lazy_seconds, "lazy_hit": cache_hit_seconds},
        "full_graph": str(full_dir / "attribution_graph.json"),
        "selective_graph": str(selective_dir / "attribution_graph.json"), "lazy_graph": str(lazy_path),
        "original_artifacts_unchanged": True, "second_query_started_no_worker": True,
        "original_artifact_sha256": immutable_before,
    }
    (run / "preflight/graph_equivalence.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
