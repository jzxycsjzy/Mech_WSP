import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from .agent import OpenAIEditor
from .config import Config, DataConfig, EditorConfig
from .evaluation import Generation, Score
from .io import write_jsonl
from .pipeline import Pipeline
from .tools import EditingTools


class SyntheticBackend:
    identity = "synthetic-smoke-only"

    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.zero_()

    def generate(self, cases):
        response = "PASS" if self.model.weight.item() > 0 else "FAIL"
        return [Generation(c.case_id, response, response, 1, "eos") for c in cases]

    def reload_weights(self, revision):
        return {"revision": revision, "synthetic": True}

    def activations(self, case, layers):
        return {"case_id": case.case_id, "layers": layers, "synthetic": True}

    def export(self, path):
        raise ValueError("Synthetic smoke is not an exportable language model")


class SyntheticEvaluator:
    name = "synthetic-smoke-only-NOT-IFEval"

    def score(self, case, response):
        result = response == "PASS"
        return Score((result,), (result,))


class SyntheticPipeline(Pipeline):
    """Offline scalar-write fixture, not an experiment launcher."""

    def _editor_tools(self, config):
        if not isinstance(self.backend, SyntheticBackend) or not isinstance(
            self.evaluator, SyntheticEvaluator
        ):
            raise ValueError("SyntheticPipeline requires a synthetic backend and evaluator")
        return EditingTools if config.prompt_template == "legacy" else super()._editor_tools(config)


class ScriptedMessage:
    def __init__(self, value):
        self.value = value

    def model_dump(self, **kwargs):
        return self.value


class ScriptedClient:
    """Exercises the SDK protocol without credentials, network or model download."""

    def __init__(self, messages=None):
        import json

        self.messages = iter(
            messages
            if messages is not None
            else [
                {
                    "role": "assistant",
                    "content": "Set the synthetic decision weight positive.",
                    "tool_calls": [
                        {
                            "id": "smoke_edit",
                            "type": "function",
                            "function": {
                                "name": "edit_weight",
                                "arguments": json.dumps(
                                    {
                                        "name": "weight",
                                        "operation": "set",
                                        "values": 1.0,
                                        "reason": "Synthetic smoke: test parameter-only repair",
                                    }
                                ),
                            },
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "smoke_eval",
                            "type": "function",
                            "function": {
                                "name": "evaluate_cases",
                                "arguments": '{"case_ids":["smoke-1"],"variant":"both"}',
                            },
                        },
                    ],
                },
                {"role": "assistant", "content": "Synthetic repair verified by paired evaluation."},
            ]
        )
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        value = next(self.messages)
        choice = SimpleNamespace(
            message=ScriptedMessage(value),
            finish_reason="tool_calls" if value.get("tool_calls") else "stop",
        )
        return SimpleNamespace(choices=[choice])


def run_smoke(output_root: Path) -> dict:
    output_root = output_root.resolve()
    fixture = output_root / f"synthetic-input-{uuid.uuid4().hex[:8]}.jsonl"
    write_jsonl(
        fixture,
        [
            {
                "key": "smoke-1",
                "prompt": "Synthetic fixture: respond PASS.",
                "instruction_id_list": ["synthetic:pass"],
                "kwargs": [{}],
            }
        ],
    )
    config = replace(
        Config(),
        output_root=str(output_root),
        data=DataConfig(path=str(fixture)),
        editor=EditorConfig(
            prompt_template="legacy", max_rounds=4, max_tool_calls=8, max_forward_passes=2
        ),
    )
    result = SyntheticPipeline(
        config,
        backend=SyntheticBackend(),
        evaluator=SyntheticEvaluator(),
        editor=OpenAIEditor(config.editor, ScriptedClient()),
    ).run()
    if not result["accepted"] or result["final"]["strict_prompt_accuracy"] != 1.0:
        raise RuntimeError("Synthetic smoke failed")
    return result
