import argparse
import json
import os
import random
import shutil
from dataclasses import replace
from pathlib import Path

from lrp_editing.data import Dataset
from lrp_editing.editor_policy import require_current_editor
from lrp_editing.evolution.settings import load_settings
from lrp_editing.evolution.upstream import activate
from lrp_editing.io import file_hash

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SYN = OUT.parent / "ifeval_synthetic_5k_seed0_v8/data"
ORIG = OUT.parent / "ifeval_core_70_30_v1/split"
TAGS = (
    "punctuation:no_comma",
    "combination:repeat_prompt",
    "keywords:forbidden_words",
    "length_constraints:number_words",
    "change_case:english_lowercase",
    "length_constraints:number_sentences",
    "combination:two_responses",
)


def save(p, b):
    if not isinstance(b, bytes):
        b = (json.dumps(b, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if p.exists():
        if p.read_bytes() != b:
            raise ValueError(f"Frozen file changed: {p}")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(b)
    tmp.replace(p)


def read(p):
    return json.loads(p.read_bytes())


def data(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def pure_tag(row):
    tags = row["instruction_id_list"]
    if len(tags) != 1:
        raise ValueError(f"Case {row['key']} does not have exactly one instruction type")
    return tags[0]


def verify_batch(ids, tag, lookup):
    if len(ids) != 3 or len(set(ids)) != 3 or any(pure_tag(lookup[k]) != tag for k in ids):
        raise ValueError("Mixed, duplicate, or undersized editing mini-batch")


def prepare():
    ref = read(OUT.parent / "ifeval_grpo_verifier_v6/protocol.json")
    assert (
        file_hash(SYN / "train.jsonl")
        == read(SYN / "complete.json")["train_sha256"]
        == ("8fd9d025f2104f164aefd417ad9a28228b831077fb6ba9e26dd39611b8eb6d78")
    )
    assert all(file_hash(ORIG / f"{s}.jsonl") == ref[f"{s}_sha256"] for s in ("train", "test"))
    pool = data(SYN / "train.jsonl")
    assert len(pool) == 3077
    selected, plan = [], []
    for tag in TAGS:
        peers = sorted(
            (q for q in pool if q["instruction_id_list"] == [tag]), key=lambda q: q["key"]
        )
        chosen = random.Random("typed-edit-v9:" + tag).sample(peers, 3)
        selected.extend(chosen)
        plan.append(dict(tag=tag, ids=[str(q["key"]) for q in chosen]))
    orig_train, test = data(ORIG / "train.jsonl"), data(ORIG / "test.jsonl")
    # Independent development cases; neither training failures nor held-out outcomes select them.
    dev = random.Random(20261126).sample(sorted(orig_train, key=lambda q: q["key"]), 14)
    rows = [
        {k: q[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
        for q in selected + dev + test
    ]
    lookup = {str(r["key"]): r for r in rows}
    assert len(lookup) == len(rows) and len(test) == 162
    splits = {
        name: [str(q["key"]) for q in qs]
        for name, qs in (("train", selected), ("development", dev), ("test", test))
    }
    for batch in plan:
        verify_batch(batch["ids"], batch["tag"], lookup)
    dest = OUT / "pilot.jsonl"
    save(dest, b"".join((json.dumps(q, ensure_ascii=False) + "\n").encode() for q in rows))
    old = load_settings(ROOT / "configs/autosaddler_research_6epochs_ifeval.json")
    edit = replace(
        old.editing,
        data=replace(old.editing.data, path=str(dest), edit_case_ids=tuple(splits["train"])),
        output_root=str(OUT),
    )
    conf = replace(
        old,
        editing=edit,
        epochs=1,
        development_size=len(dev),
        manifest_path=OUT / "manifest.json",
        run_root=OUT,
        artifact_root=None,
        milestone_epochs=(),
        online_attribution=None,
    )
    assert conf.batch_size == 3 and conf.iterations == len(plan) == 7
    require_current_editor(conf.editing.editor)
    src = {
        str(f.relative_to(ROOT)): file_hash(f)
        for f in (SYN / "complete.json", ORIG / "train.jsonl", ORIG / "test.jsonl", Path(__file__))
    }
    m = dict(
        schema="typed-edit/pilot-v1",
        dataset_path=str(dest),
        dataset_sha256=file_hash(dest),
        splits=splits,
        counts={k: len(v) for k, v in splits.items()},
        settings=conf.resolved(),
        batches=plan,
        iterations=len(plan),
        source_hashes=src,
        parent="immutable original 0.6B, not RLVR or SFT",
        attribution="Forward-only mechanism_v1; no stale attribution cache or 32B teacher.",
        gpu_allocator_fraction=0.30,
    )
    save(conf.manifest_path, m)
    return conf, m


class TypedSelection:
    def __init__(self, plan, lookup):
        self.plan = plan
        self.lookup = lookup

    def select(self, cases, iteration):
        from autosaddler.v2.core.policies import TaskSelection

        if not 0 <= iteration < len(self.plan):
            raise ValueError("Iteration outside frozen plan")
        entry = self.plan[iteration]
        ids = entry["ids"]
        if set(c.case_id for c in cases) != {i for b in self.plan for i in b["ids"]}:
            raise ValueError("Engine and frozen training population differ")
        verify_batch(ids, entry["tag"], self.lookup)
        return TaskSelection(
            tuple(ids),
            dict(
                policy="exact_single_instruction",
                iteration=iteration,
                instruction_type=entry["tag"],
                epoch=0,
            ),
        )


def main(launch):
    conf, m = prepare()
    activate(conf.autosaddler_root)
    ds = Dataset.load(conf.editing.data.path)
    lookup = {c.case_id: c.to_dict() for c in ds.cases}
    policy = TypedSelection(m["batches"], lookup)
    train = ds.select(m["splits"]["train"])
    for i, b in enumerate(m["batches"]):
        assert list(policy.select(train, i).case_ids) == b["ids"]
    if not launch:
        print("Ready: seven three-case batches; pure complete instruction type, disjoint splits.")
        return
    import torch

    from lrp_editing.evolution.comparison import compare_test
    from lrp_editing.evolution.provider import AstraProvider
    from lrp_editing.evolution.runtime import EditingHost

    for fd, name, mode in (
        (9, ".shared_gpu_dev_replay.lock", "READ"),
        (8, ".v9_edit_slot.lock", "WRITE"),
    ):
        assert os.path.samestat(os.fstat(fd), (OUT.parent / name).stat())
        assert any(
            "FLOCK" in s and mode in s
            for s in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
        )
    torch.set_num_threads(conf.threads)
    torch.cuda.set_per_process_memory_fraction(0.30, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert shutil.which("copilot")
    out = OUT / "pilot"
    out.mkdir(exist_ok=True)
    host = EditingHost(conf, m, out)
    engine = host.build_engine(AstraProvider(host))
    engine.policies = replace(engine.policies, task_selection=policy)
    for event in host.store.events_of_type("BatchSampled"):
        it = event.payload["iteration"]
        assert event.payload["case_ids"] == list(
            policy.select(engine.scenario.train_cases, it).case_ids
        )
    print("Starting homogeneous AutoSaddler engine, independent base and edit deltas.", flush=True)
    result = engine.run()
    assert result.iterations == len(m["batches"])
    events = host.store.events_of_type("BatchSampled")
    assert len(events) == 7
    for event, b in zip(events, m["batches"], strict=True):
        assert event.payload["case_ids"] == b["ids"]
        verify_batch(event.payload["case_ids"], b["tag"], lookup)
    ck = host.space.export_selected(result.selected_candidate_id)
    comparison = compare_test(host, result, engine.scenario.test_cases)
    save(
        out / "completed.json",
        dict(
            iterations=result.iterations,
            selected=result.selected_candidate_id,
            development=result.development_score,
            test=result.test_score,
            manifest=file_hash(conf.manifest_path),
            **ck,
            **comparison,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "run"))
    main(ap.parse_args().action == "run")
