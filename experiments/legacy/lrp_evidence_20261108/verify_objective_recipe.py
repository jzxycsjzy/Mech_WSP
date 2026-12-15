"""Verify every retained native edit against the immutable source tensors."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from lrp_editing.io import file_hash, write_json

ROOT = Path(__file__).resolve().parent / "objective_study"
RUN = ROOT / "arms/projection_packet/1001/20261108T213301Z-5fab1e30"


def load(path):
    return json.loads(path.read_text())


def main():
    torch.set_num_threads(4)
    config = load(RUN / "config.json")
    source_path = Path(config["model"]["name_or_path"]) / "model.safetensors"
    source_hash = file_hash(source_path)
    assert source_hash == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    summary = json.loads(load(RUN / "summary.json")["editor"]["summary"])
    operations = summary["edits"]["retained"]
    assert len(operations) == 14
    names = {operation["tensor"] for operation in operations}
    checkpoint = RUN / "checkpoints/final"
    saved = load(checkpoint / "manifest.json")
    tensors = load_file(checkpoint / "weights.safetensors")
    assert set(tensors) == names and len(names) == 10
    assert file_hash(checkpoint / "weights.safetensors") == saved["weights_sha256"]
    checked = []
    with safe_open(source_path, framework="pt", device="cpu") as source:
        for name in sorted(names):
            original = source.get_tensor(name).float()
            expected = original.clone()
            mask = torch.zeros_like(original, dtype=torch.bool)
            relevant = [operation for operation in operations if operation["tensor"] == name]
            for operation in relevant:
                assert operation["operation"] == "scale_original"
                row = slice(*operation["rows"])
                column = slice(*operation["columns"])
                assert not mask[row, column].any()
                mask[row, column] = True
                expected[row, column] = original[row, column] * operation["factor"]
            assert torch.equal(tensors[name], expected), name
            checked.append(
                {
                    "tensor": name,
                    "operations": relevant,
                    "selected_elements": int(mask.sum()),
                    "actually_changed_elements": int((expected != original).sum()),
                    "delta_l2": float((expected.double() - original.double()).norm()),
                    "all_values_exact": True,
                    "outside_regions_unchanged": True,
                }
            )
    selected = sum(item["selected_elements"] for item in checked)
    assert selected == summary["edits"]["selected_elements"] == 664576
    assert file_hash(source_path) == source_hash
    result = {
        "status": "passed",
        "source_sha256": source_hash,
        "checkpoint_sha256": saved["weights_sha256"],
        "final_record_sha256": file_hash(RUN / "final.jsonl"),
        "agent_log_sha256": file_hash(RUN / "agent.jsonl"),
        "verification_script_sha256": file_hash(Path(__file__)),
        "unique_tensors": len(names),
        "regions": len(operations),
        "selected_elements": selected,
        "all_values_checked_not_spot_checks": True,
        "only_declared_native_scales_remain": True,
        "checks": checked,
    }
    write_json(ROOT / "1001_mechanism_verification.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}))


if __name__ == "__main__":
    main()
