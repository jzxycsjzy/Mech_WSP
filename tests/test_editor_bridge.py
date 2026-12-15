import json
import tempfile
import threading
import time
from pathlib import Path

import pytest
from test_pipeline_tools import make_tools

from lrp_editing.config import EditorConfig
from lrp_editing.editor_bridge import LocalToolEditor, request
from lrp_editing.prompts import system_prompt


@pytest.fixture
def socket_root():
    # TMPDIR is project-contained on the server and shorter than this nested checkout.
    with tempfile.TemporaryDirectory(prefix="ipc-") as directory:
        yield Path(directory)


@pytest.mark.parametrize("context_probes", [False, True])
def test_external_editor_uses_same_bounded_tools(dataset, tmp_path, context_probes, socket_root):
    tools = make_tools(dataset, tmp_path, context_probes=context_probes)
    session = tmp_path / "session.json"
    profile = "mit_exp8_evidence" if context_probes else "mit_exp8_ifeval"
    config = EditorConfig(
        prompt_template=profile, max_forward_passes=7, context_probes=context_probes
    )
    editor = LocalToolEditor(config, session, socket_root, timeout_seconds=10)
    results = []
    thread = threading.Thread(
        target=lambda: results.append(editor.run([], tools, tmp_path / "transcript.jsonl"))
    )
    thread.start()
    deadline = time.monotonic() + 5
    while not session.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.exists()
    response = request(
        session,
        {
            "action": "call",
            "tool": "edit_weight",
            "arguments": {
                "name": "weight",
                "operation": "set",
                "values": 1,
                "reason": "bridge test",
            },
        },
    )
    assert response["ok"]
    assert tools.backend.model.weight.item() == 1
    denied = request(
        session,
        {
            "action": "call",
            "tool": "get_case",
            "arguments": {"case_id": "holdout"},
        },
    )
    assert not denied["ok"]
    assert request(session, {"action": "finish", "summary": "Parameter-only edit submitted"})["ok"]
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert results[0].tool_calls == 2
    assert results[0].rounds is None
    descriptor = json.loads(session.read_text())
    assert descriptor["system_prompt"] == system_prompt(config)
    assert "budget of 7 forward passes" in descriptor["system_prompt"]
    assert descriptor["prompt_template"] == profile
    assert (
        "probe_context" in {t["function"]["name"] for t in descriptor["tools"]}
    ) == context_probes
    assert descriptor["status"] == "completed"
    assert not Path(descriptor["socket"]).exists()


def test_input_mutation_aborts_external_editor(dataset, tmp_path, socket_root):
    tools = make_tools(dataset, tmp_path)
    session = tmp_path / "session.json"
    editor = LocalToolEditor(EditorConfig(), session, socket_root, timeout_seconds=10)
    errors = []

    def run():
        try:
            editor.run([], tools, tmp_path / "transcript.jsonl")
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 5
    while not session.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.exists()
    dataset.source.write_text("changed")
    response = request(session, {"action": "call", "tool": "list_weights", "arguments": {}})
    thread.join(timeout=5)
    assert response["fatal"]
    assert not thread.is_alive()
    assert errors and "Input dataset changed" in errors[0]
    assert json.loads(session.read_text())["status"] == "failed"
