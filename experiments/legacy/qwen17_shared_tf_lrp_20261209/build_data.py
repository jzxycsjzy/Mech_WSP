"""Build the fixed 190/189/162 IFEval protocol without model-dependent choices.

Run from any directory with Python 3.10+: python -B build_data.py [--check].
Source files under data/sources are frozen copies; this script never downloads,
changes existing outputs, or runs a model. Paths in the protocol are run-relative.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
SEED = "qwen17-middle3-half379-v1"
BATCH_ORDER_DOMAIN = SEED + ":batch-order:"
SOURCE_HASHES = {
    "huggingface_ifeval.jsonl": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    "historical_pilot.jsonl": "ddc5791632dd89d89ac74c16f6522a748e9468bbe047762fe5818a4d09b00c8b",
    "historical_protocol.json": "c68163d26292d3b7d1e6d1aea2a5c8988aec82aa21e75b6f9ca774269a02d840",
    "historical_split_manifest.json": "4c0e96115de930d7b87b039dce56c58af406f8d419dd4eeee4316bfc9d962003",
    "huggingface_provenance.json": "d969a5ead093fe3f67ce41fc288184ccf3fd4753290dc9a5801018c58fd9eccc",
}
HISTORICAL_HASHES = {
    "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "data/historical_train379.jsonl": "d32a60a03ae6ab1b77af03e28365414734e68ff80d2f090d0ec8af5b881b16e8",
    "data/test.jsonl": "46ba7a8ecefc330029fcace0657ce06f16ca33795c662498a32e56c32edcc44e",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def rows_from_bytes(value):
    return [json.loads(line) for line in value.splitlines() if line.strip()]


def jsonl_bytes(rows):
    # This serialization reconstructs the original Google Research file bytes.
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode()


def protocol_bytes(protocol):
    return (json.dumps(protocol, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode()


def build_bundle(sources):
    for name, digest in SOURCE_HASHES.items():
        require(name in sources and sha256(sources[name]) == digest, f"Source checksum mismatch: {name}")
    full = rows_from_bytes(sources["huggingface_ifeval.jsonl"])
    pilot = {str(row["key"]): row for row in rows_from_bytes(sources["historical_pilot.jsonl"])}
    old_protocol = json.loads(sources["historical_protocol.json"])
    old_manifest = json.loads(sources["historical_split_manifest.json"])
    test_ids = old_protocol["splits"]["test"]
    test_set = set(test_ids)
    require(len(test_ids) == len(test_set) == 162, "Historical test IDs are not 162 unique cases")
    require(len(full) == len({row["key"] for row in full}) == 541, "Full dataset ID coverage differs")
    require(all(case_id in pilot for case_id in test_ids), "Historical test rows are missing")
    changes = [str(row["key"]) for row in full if str(row["key"]) in test_set and row != pilot[str(row["key"])]]
    require(changes == ["2785"], "Unexpected Hugging Face versus historical test differences")
    historical = [pilot[str(row["key"])] if str(row["key"]) in test_set else row for row in full]
    pool = [row for row in historical if str(row["key"]) not in test_set]
    test = [row for row in historical if str(row["key"]) in test_set]
    require([str(row["key"]) for row in test] == test_ids, "Historical test order differs")
    require(len(pool) == 379, "Historical training pool is not 379")
    require(len({re.sub(r"\s+", " ", row["prompt"]).strip() for row in historical}) == 541,
            "Duplicate normalized prompts require group-aware splitting")
    for row in historical:
        require(1 <= len(row["instruction_id_list"]) == len(row["kwargs"]), "Instruction/kwargs coverage differs")

    files = {f"data/sources/{name}": sources[name] for name in SOURCE_HASHES}
    files.update({
        "data/input_data.jsonl": jsonl_bytes(historical),
        "data/historical_train379.jsonl": jsonl_bytes(pool),
        "data/test.jsonl": jsonl_bytes(test),
    })
    require(old_manifest["source_sha256"] == HISTORICAL_HASHES["data/input_data.jsonl"], "Historical manifest source differs")
    for split, filename in (("train", "data/historical_train379.jsonl"), ("test", "data/test.jsonl")):
        require(old_manifest["sha256"][f"{split}.jsonl"] == HISTORICAL_HASHES[filename], "Historical split checksum differs")
    for filename, digest in HISTORICAL_HASHES.items():
        require(sha256(files[filename]) == digest, f"Historical byte reconstruction failed: {filename}")

    groups = defaultdict(list)
    for row in pool:
        groups[row["instruction_id_list"][0]].append(row)
    quotas = {tag: len(rows) // 2 for tag, rows in groups.items()}
    odd = sorted((tag for tag, rows in groups.items() if len(rows) % 2), key=lambda tag: sha256(SEED + ":quota:" + tag))
    extras = 190 - sum(quotas.values())
    require(0 <= extras <= len(odd), "Cannot allocate the requested primary-stratified split")
    for tag in odd[:extras]:
        quotas[tag] += 1
    train, development, batches, batch_metadata = [], [], [], []
    for tag in sorted(groups):
        ordered = sorted(groups[tag], key=lambda row: sha256(SEED + ":case:" + str(row["key"])))
        selected = ordered[:quotas[tag]]
        train.extend(selected)
        development.extend(ordered[quotas[tag]:])
        for start in range(0, len(selected), 3):
            ids = [str(row["key"]) for row in selected[start:start + 3]]
            batches.append(ids)
            batch_metadata.append({"batch_index": len(batches) - 1, "primary_constraint": tag,
                                   "case_ids": ids, "size": len(ids), "partial": len(ids) < 3})
    batch_metadata.sort(key=lambda batch: sha256(
        BATCH_ORDER_DOMAIN + batch["primary_constraint"] + ":" + ",".join(batch["case_ids"])
    ))
    batch_metadata = [{**batch, "batch_index": index} for index, batch in enumerate(batch_metadata)]
    batches = [batch["case_ids"] for batch in batch_metadata]
    train_lookup = {str(row["key"]): row for row in train}
    train = [train_lookup[case_id] for batch in batches for case_id in batch]
    parts = {"train": train, "development": development, "test": test}
    files["data/train.jsonl"] = jsonl_bytes(train)
    files["data/development.jsonl"] = jsonl_bytes(development)
    categories = [{"primary_constraint": tag, "pool": len(groups[tag]), "train": quotas[tag],
                   "development": len(groups[tag]) - quotas[tag],
                   "test": sum(row["instruction_id_list"][0] == tag for row in test)} for tag in sorted(groups)]
    balance = [{"instruction_id": tag,
                "prompt_counts": {name: sum(tag in row["instruction_id_list"] for row in rows) for name, rows in parts.items()},
                "instance_counts": {name: sum(row["instruction_id_list"].count(tag) for row in rows) for name, rows in parts.items()}}
               for tag in sorted({tag for row in historical for tag in row["instruction_id_list"]})]
    protocol = {
        "schema": "qwen17-middle3-data/v1",
        "dataset_path": "data/input_data.jsonl",
        "fixed_splits": {name: [str(row["key"]) for row in rows] for name, rows in parts.items()},
        "training_batches": batches,
        "training_batch_metadata": batch_metadata,
        "counts": {name: len(rows) for name, rows in parts.items()},
        "instruction_instance_counts": {name: sum(len(row["instruction_id_list"]) for row in rows) for name, rows in parts.items()},
        "epochs": 1,
        "max_batch_size": 3,
        "iterations": len(batches),
        "batch_size_counts": {str(size): count for size, count in sorted(Counter(map(len, batches)).items())},
        "split_seed": SEED,
        "batch_order_seed_domain": BATCH_ORDER_DOMAIN,
        "split_algorithm": {
            "quota": "floor(n/2) for each primary type; SHA256(seed + ':quota:' + type) orders odd-type extras until 190 train",
            "within_type": "SHA256(seed + ':case:' + original case ID), ascending; prefix is train and suffix is development",
            "type_order": "ascending full instruction ID when assigning splits and forming batches, before batch shuffle",
            "primary_constraint": "original instruction_id_list[0]; every original constraint and kwargs entry remains intact",
            "batching": "form contiguous chunks of at most 3 within each training type; retain all partial tails; each train case once",
            "batch_order": "sort completed homogeneous batches by SHA256(batch_order_seed_domain + primary_constraint + ':' + comma-joined case IDs); training split order is the flattened shuffled plan",
            "secondary_balance": "No model-dependent selection or post-hoc swaps; primary-only stratification, secondary counts disclosed",
        },
        "categories": categories,
        "instruction_type_balance": balance,
        "historical_identity": {
            "source_sha256": HISTORICAL_HASHES["data/input_data.jsonl"],
            "pool379_sha256": HISTORICAL_HASHES["data/historical_train379.jsonl"],
            "test162_sha256": HISTORICAL_HASHES["data/test.jsonl"],
            "test_manifest": "data/sources/historical_protocol.json",
            "restored_test_case_ids": ["2785"],
            "restoration_note": "Use frozen historical prompt requiring at least 3 placeholders; current Hugging Face variant says at least one while checker still requires 3.",
            "old_development_ids": old_protocol["splits"]["development"],
            "old_synthetic_training_included": False,
        },
        "selection_policy": "Retain full-training preservation guard and development-only selection; no test cases or outcomes enter optimization.",
        "evaluation_note": "Historical 162-case comparison set has been reused; it is not a new blind test.",
        "file_sha256": {name: sha256(value) for name, value in sorted(files.items())},
    }
    validate_bundle(files, protocol)
    return files, protocol


def validate_bundle(files, protocol):
    for filename, digest in HISTORICAL_HASHES.items():
        require(filename in files and sha256(files[filename]) == digest, f"Historical checksum mismatch: {filename}")
    require(set(files) == set(protocol["file_sha256"]), "File manifest coverage differs")
    for filename, value in files.items():
        require(sha256(value) == protocol["file_sha256"][filename], f"File checksum mismatch: {filename}")
    rows = rows_from_bytes(files["data/input_data.jsonl"])
    lookup = {str(row["key"]): row for row in rows}
    splits = protocol["fixed_splits"]
    require(set(splits) == {"train", "development", "test"}, "Split names differ")
    require({name: len(ids) for name, ids in splits.items()} == {"train": 190, "development": 189, "test": 162}, "Split counts differ")
    joined = [case_id for ids in splits.values() for case_id in ids]
    require(all(isinstance(case_id, str) for case_id in joined), "Case IDs must be strings")
    require(len(joined) == len(set(joined)) == len(lookup) == 541 and set(joined) == set(lookup), "Split disjoint coverage or duplicate check failed")
    expected_test = json.loads(files["data/sources/historical_protocol.json"])["splits"]["test"]
    require(splits["test"] == expected_test, "Historical test identity/order changed")
    for name, ids in splits.items():
        require(rows_from_bytes(files[f"data/{name}.jsonl"]) == [lookup[case_id] for case_id in ids], f"Split data differs: {name}")
    instructions = {name: sum(len(lookup[case_id]["instruction_id_list"]) for case_id in ids) for name, ids in splits.items()}
    require(instructions == protocol["instruction_instance_counts"] == {"train": 291, "development": 291, "test": 252}, "Instruction counts differ")
    batches = protocol["training_batches"]
    require(len(batches) == 72 and Counter(map(len, batches)) == {3: 55, 2: 8, 1: 9}, "Batch count/size differs")
    require([case_id for batch in batches for case_id in batch] == splits["train"], "Batch coverage/order differs")
    require(len(protocol["training_batch_metadata"]) == len(batches), "Batch metadata coverage differs")
    for index, (batch, metadata) in enumerate(zip(batches, protocol["training_batch_metadata"], strict=True)):
        primaries = {lookup[case_id]["instruction_id_list"][0] for case_id in batch}
        require(len(primaries) == 1, "Mixed primary constraint in batch")
        expected = {"batch_index": index, "primary_constraint": next(iter(primaries)), "case_ids": batch,
                    "size": len(batch), "partial": len(batch) < 3}
        require(metadata == expected, "Batch metadata differs")
    require(protocol["epochs"] == 1 and protocol["iterations"] == len(batches), "Epoch/iteration coverage differs")


def write_bundle(root, files, protocol, check=False):
    root = Path(root).resolve()
    payloads = {**files, "data_protocol.json": protocol_bytes(protocol)}
    # Check every existing file before creating any missing one.
    for relative, value in payloads.items():
        target = (root / relative).resolve()
        require(target.is_relative_to(root), f"Output path escapes run root: {relative}")
        if target.exists():
            require(target.read_bytes() == value, f"Frozen file differs: {target}")
        else:
            require(not check, f"Frozen file missing: {target}")
    if not check:
        for relative, value in payloads.items():
            target = root / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify only; do not create files")
    args = parser.parse_args()
    sources = {name: (ROOT / "data" / "sources" / name).read_bytes() for name in SOURCE_HASHES}
    files, protocol = build_bundle(sources)
    write_bundle(ROOT, files, protocol, check=args.check)
    print(json.dumps({"counts": protocol["counts"], "batches": len(protocol["training_batches"]),
                      "instruction_instances": protocol["instruction_instance_counts"],
                      "data_protocol_sha256": sha256(protocol_bytes(protocol)),
                      "verified_only": args.check}, sort_keys=True))


if __name__ == "__main__":
    main()
