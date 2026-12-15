"""Isolated current-parent attribution worker; never import into the inference process."""

import argparse
import json
import os
from pathlib import Path

import torch

from .adapter import Request, attribute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = json.loads(args.request.read_text())
    fraction = float(os.environ.get('LRP_GRAPH_GPU_FRACTION','1'))
    if not 0 < fraction <= 1:
        raise ValueError('Invalid graph GPU allocator fraction')
    if values.get('device') == 'cuda:0':
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in ("model", "parent_manifest", "blob_root"):
        if values.get(name) is not None:
            values[name] = Path(values[name])
    print(json.dumps(attribute(Request(**values), output_dir=args.output)))


if __name__ == "__main__":
    main()
