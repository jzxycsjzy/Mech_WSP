import json
from dataclasses import replace

import httpx
import pytest
from openai import OpenAI
from test_pipeline_tools import make_tools

from lrp_editing.agent import OpenAIEditor
from lrp_editing.config import EditorConfig
from lrp_editing.prompts import system_prompt
from lrp_editing.smoke import ScriptedClient


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
@pytest.mark.parametrize(
    "prompt_template,context_probes",
    [
        ("legacy", False),
        ("mit_exp8_ifeval", False),
        ("mit_exp8_evidence", False),
        ("mit_exp8_evidence", True),
    ],
)
def test_real_sdk_serializes_tool_roundtrip(
    api, prompt_template, context_probes, dataset, tmp_path
):
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "gpt-6-astra"
        assert not body["parallel_tool_calls"]
        names = {
            tool["function"]["name"] if api == "chat_completions" else tool["name"]
            for tool in body["tools"]
        }
        assert ("probe_context" in names) == context_probes
        if api == "chat_completions":
            message = (
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call_1",
                            "function": {"name": "list_weights", "arguments": "{}"},
                        }
                    ],
                }
                if len(seen) == 1
                else {"role": "assistant", "content": "Finished."}
            )
            value = {
                "id": f"chatcmpl_{len(seen)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-6-astra",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if len(seen) == 1 else "stop",
                    }
                ],
            }
        else:
            output = (
                [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "list_weights",
                        "arguments": "{}",
                        "status": "completed",
                    }
                ]
                if len(seen) == 1
                else [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "Finished.", "annotations": []}
                        ],
                    }
                ]
            )
            value = {
                "id": f"resp_{len(seen)}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-6-astra",
                "output": output,
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "auto",
            }
        return httpx.Response(200, json=value)

    client = OpenAI(
        api_key="test-key-not-a-credential",
        base_url="https://sdk-test.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    tools = make_tools(dataset, tmp_path, context_probes=context_probes)
    config = EditorConfig(
        api=api,
        prompt_template=prompt_template,
        max_forward_passes=7,
        context_probes=context_probes,
    )
    editor = OpenAIEditor(config, client)
    result = editor.run(
        [{"type": "text", "text": "Inspect weights."}], tools, tmp_path / "agent.jsonl"
    )
    client.close()
    assert result.status == "completed"
    assert result.tool_calls == 1
    assert result.summary == "Finished."
    conversation = seen[1]["messages" if api == "chat_completions" else "input"]
    assert conversation[0] == {"role": "system", "content": system_prompt(config)}
    if prompt_template.startswith("mit_exp8"):
        assert "budget of 7 forward passes" in conversation[0]["content"]
        assert "{{" not in conversation[0]["content"]
    if prompt_template == "mit_exp8_evidence":
        assert "no-LRP experiment" not in conversation[0]["content"]
        assert "debug-xai.evidence-packet.v1" in conversation[0]["content"]
    if context_probes:
        assert "prefix_preserving_key" in conversation[0]["content"]
        assert "does not expose teacher-forced" not in conversation[0]["content"]
    tool_output = conversation[-1]
    if api == "chat_completions":
        assert tool_output["role"] == "tool"
        assert tool_output["tool_call_id"] == "call_1"
        assert json.loads(tool_output["content"])["ok"]
    else:
        assert not seen[0]["store"]
        assert tool_output["type"] == "function_call_output"
        assert tool_output["call_id"] == "call_1"
        assert json.loads(tool_output["output"])["ok"]


def test_malformed_calls_recover_and_round_budget_stops(dataset, tmp_path):
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "bad",
                    "type": "function",
                    "function": {"name": "edit_weight", "arguments": "{not-json"},
                }
            ],
        },
        {"role": "assistant", "content": "No edit."},
    ]
    tools = make_tools(dataset, tmp_path)
    result = OpenAIEditor(EditorConfig(), ScriptedClient(messages)).run(
        [], tools, tmp_path / "recovery.jsonl"
    )
    assert result.status == "completed"
    assert tools.tool_calls == 1
    assert tools.backend.model.weight.item() == 0
    tools = make_tools(dataset, tmp_path / "limited")
    result = OpenAIEditor(replace(EditorConfig(), max_rounds=1), ScriptedClient(messages)).run(
        [], tools, tmp_path / "limited.jsonl"
    )
    assert result.status == "max_rounds"


def test_missing_credentials_do_not_guess_a_key(monkeypatch):
    monkeypatch.delenv("TEST_EDITOR_KEY", raising=False)
    editor = OpenAIEditor(EditorConfig(api_key_env="TEST_EDITOR_KEY"))
    with pytest.raises(ValueError, match="TEST_EDITOR_KEY"):
        editor._client()


def test_prompt_override_usage_callback_and_deadline(dataset, tmp_path, monkeypatch):
    times = iter([1.0, 2.0, 2.5])
    monkeypatch.setattr("lrp_editing.agent.time.monotonic", lambda: next(times))
    responses = []
    client = ScriptedClient([{"role": "assistant", "content": "Finished."}])
    seen = []
    original = client.chat.completions.create

    def create(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)

    client.chat.completions.create = create
    result = OpenAIEditor(EditorConfig(), client).run(
        [],
        make_tools(dataset, tmp_path),
        tmp_path / "deadline.jsonl",
        prompt_override="Parent-relative test prompt.",
        deadline=3.0,
        on_response=responses.append,
    )
    assert result.status == "completed" and len(responses) == 1
    assert seen[0]["timeout"] == 1.0
    assert seen[0]["messages"][0]["content"] == "Parent-relative test prompt."


def test_expired_deadline_never_calls_api(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr("lrp_editing.agent.time.monotonic", lambda: 5.0)
    result = OpenAIEditor(EditorConfig(), ScriptedClient([])).run(
        [], make_tools(dataset, tmp_path), tmp_path / "expired.jsonl", deadline=4.0
    )
    assert result.status == "timeout" and not result.tool_calls
