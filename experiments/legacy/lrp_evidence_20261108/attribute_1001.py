"""Attribute a punctuation or itinerary-start objective on the untouched baseline."""

import argparse
import json
from pathlib import Path

from external.debug_xai.adapter import Request, attribute
from lrp_editing.config import load_config
from lrp_editing.data import Dataset
from lrp_editing.io import write_json

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--itinerary-start", action="store_true")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/3272_none.json")
    case = Dataset.load(config.data.path).select(["1001"])[0]
    protocol = json.loads((ROOT / "protocol.json").read_text())
    baseline = next(
        row
        for row in map(
            json.loads,
            (Path(protocol["reference_baseline"]) / "baseline.jsonl").read_text().splitlines(),
        )
        if row["case_id"] == case.case_id
    )
    response = baseline["generation"]["raw_response"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model.name_or_path, local_files_only=True)
    if args.itinerary_start:
        prefix = ""
        first = tokenizer.encode(response, add_special_tokens=False)[0]
        target = tokenizer.decode([first], clean_up_tokenization_spaces=False)
        assert target == "In", "The declared itinerary-start hypothesis assumes the In baseline"
        contrast = "Day"
        destination = ROOT / "full_graphs/1001_itinerary_start"
    else:
        prefix, target, contrast = response[: response.index(",")], ",", "\n"
        destination = ROOT / "full_graphs/1001"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": case.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    result = attribute(
        Request(
            model=Path(config.model.name_or_path),
            prompt=prompt,
            error_prefix=prefix,
            target_token=target,
            contrast_token=contrast,
            threads=4,
            chunk_size=4,
        ),
        output_dir=destination,
    )
    write_json(
        destination / "index.json",
        {
            case.case_id: {
                "case_fingerprint": case.fingerprint,
                "raw_response": response,
                "graph": "attribution_graph.json",
            }
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
