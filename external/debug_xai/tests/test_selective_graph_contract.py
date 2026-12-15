"""Adapter contract checks using pure arrays and mocked token/config dependencies."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from external.debug_xai import adapter


def test_only_requested_connection_kernels_are_called():
    called = []

    class Engine:
        def compute_connection_matrix_gen(self, source, target, *, node_threshold):
            called.append((source, target, node_threshold))
            yield {"type": "result", "payload": {
                "matrix": np.eye(2), "real_source_rel": np.ones(2), "real_target_rel": np.ones(2),
            }}

    matrices = list(adapter.connection_matrices(Engine(), adapter.stage_layout(28, "block"), 2, [12, 13, 14]))
    assert called == [(11, 12, 0.0), (12, 13, 0.0), (13, 14, 0.0)]
    assert [(a, b) for a, b, _ in matrices] == [
        ("L11.post", "L12.post"), ("L12.post", "L13.post"), ("L13.post", "L14.post"),
    ]


def test_prepare_keeps_all_29_stages_but_declares_three_matrices(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    config = SimpleNamespace(model_type="qwen3", vocab_size=20, max_position_embeddings=128,
                             num_hidden_layers=28, num_attention_heads=16)

    class Tokenizer:
        is_fast = True

        def __call__(self, *args, **kwargs):
            return {"input_ids": [1, 2], "offset_mapping": [(0, 1), (1, 2)]}

        def decode(self, ids, **kwargs):
            return "ab" if ids == [1, 2] else "a"

        def convert_ids_to_tokens(self, token_id):
            return "a"

    request = adapter.Request(model=Path(tmp_path), prompt="ab", target_token="a", target_token_id=3,
                              exact_input_ids=(1, 2), graph_format="dense_npz", transition_layers=(12, 13, 14))
    with patch.object(adapter.AutoConfig, "from_pretrained", return_value=config), patch.object(
        adapter.AutoTokenizer, "from_pretrained", return_value=Tokenizer()
    ):
        _, _, ids, meta = adapter.prepare(request)
    assert ids == [1, 2]
    assert len(meta["stages"]) == 29
    assert meta["expected_nodes"] == 58
    assert meta["expected_edges"] == 12
    assert meta["transition_coverage"]["requested_layers"] == [12, 13, 14]
