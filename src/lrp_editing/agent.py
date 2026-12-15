import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import EditorConfig
from .io import append_jsonl, canonical_json
from .prompts import system_prompt
from .tools import EditingTools


@dataclass(frozen=True)
class EditorResult:
    status: str
    summary: str
    rounds: int | None
    tool_calls: int
    forward_passes: int

    def to_dict(self) -> dict:
        return asdict(self)


class OpenAIEditor:
    def __init__(self, config: EditorConfig, client=None):
        self.config = config
        self.client = client

    def _client(self):
        if self.client is None:
            from openai import OpenAI

            key = os.environ.get(self.config.api_key_env)
            if not key:
                raise ValueError(f"Set {self.config.api_key_env} before running the editor")
            self.client = OpenAI(
                api_key=key,
                base_url=os.environ.get(self.config.base_url_env) or None,
                timeout=self.config.timeout_seconds,
                max_retries=self.config.max_retries,
            )
        return self.client

    def run(
        self,
        content: list[dict],
        tools: EditingTools,
        transcript: Path,
        *,
        prompt_override: str | None = None,
        deadline: float | None = None,
        on_response=None,
    ) -> EditorResult:
        client = self._client()
        config = self.config
        prompt = system_prompt(config) if prompt_override is None else prompt_override
        if config.api == "responses":
            converted = [
                {"type": "input_text", "text": part["text"]}
                if part["type"] == "text"
                else {"type": "input_image", "image_url": part["image_url"]["url"]}
                for part in content
            ]
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": converted},
            ]
        else:
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ]
        append_jsonl(transcript, {"event": "start", "api": config.api, "messages": messages})
        summary = ""
        status = "max_rounds"
        for round_number in range(1, config.max_rounds + 1):
            if deadline is not None and time.monotonic() >= deadline:
                status = "timeout"
                break
            repair_budget = getattr(tools, "repair_budget", None)
            if repair_budget is not None:
                repair_budget.charge("round")
            kwargs = {"model": config.model, "parallel_tool_calls": False}
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status = "timeout"
                    break
                kwargs["timeout"] = min(config.timeout_seconds, remaining)
            if config.api == "responses":
                kwargs.update(
                    input=messages,
                    tools=[
                        {"type": "function", **t["function"], "strict": False}
                        for t in tools.schemas
                    ],
                    max_output_tokens=config.max_output_tokens,
                    store=False,
                )
                if config.reasoning_effort:
                    kwargs["reasoning"] = {"effort": config.reasoning_effort}
                    kwargs["include"] = ["reasoning.encrypted_content"]
                response = client.responses.create(**kwargs)
                if on_response:
                    on_response(response)
                items = [item.model_dump(exclude_none=True) for item in response.output]
                messages.extend(items)
                summary = response.output_text or summary
                calls = [
                    (item["call_id"], item["name"], item["arguments"])
                    for item in items
                    if item["type"] == "function_call"
                ]
                incomplete = response.status != "completed"
                append_jsonl(
                    transcript, {"event": "response", "round": round_number, "items": items}
                )
            else:
                kwargs.update(
                    messages=messages,
                    tools=tools.schemas,
                    max_completion_tokens=config.max_output_tokens,
                )
                if config.reasoning_effort:
                    kwargs["reasoning_effort"] = config.reasoning_effort
                response = client.chat.completions.create(**kwargs)
                if on_response:
                    on_response(response)
                if not response.choices:
                    raise ValueError("Editor returned no choices")
                choice = response.choices[0]
                message = choice.message.model_dump(exclude_none=True)
                messages.append(message)
                summary = message.get("content") or summary
                calls = [
                    (call["id"], call["function"]["name"], call["function"]["arguments"])
                    for call in message.get("tool_calls", [])
                ]
                incomplete = choice.finish_reason not in ("stop", "tool_calls")
                append_jsonl(
                    transcript, {"event": "response", "round": round_number, "message": message}
                )
            if incomplete:
                status = "incomplete_response"
                break
            if not calls:
                status = "completed"
                break
            for call_id, name, arguments in calls:
                try:
                    parsed = json.loads(arguments)
                except (json.JSONDecodeError, TypeError):
                    # Malformed requests also spend a tool call.
                    parsed = None
                result = tools.dispatch(name, parsed)
                output = canonical_json(result)
                if config.api == "responses":
                    messages.append(
                        {"type": "function_call_output", "call_id": call_id, "output": output}
                    )
                else:
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
                append_jsonl(
                    transcript,
                    {"event": "tool_result", "call_id": call_id, "name": name, "result": result},
                )
            if getattr(tools, "submitted", False):
                status = "completed"
                summary = tools.submission_reason
                break
            if tools.tool_calls >= config.max_tool_calls:
                status = "max_tool_calls"
                break
        if deadline is not None and time.monotonic() >= deadline:
            status = "timeout"
        result = EditorResult(status, summary, round_number, tools.tool_calls, tools.forward_passes)
        append_jsonl(transcript, {"event": "finished", **result.to_dict()})
        return result
