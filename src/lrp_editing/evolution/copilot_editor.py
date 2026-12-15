import asyncio
import json
import shutil
import time
from dataclasses import asdict, is_dataclass

from autosaddler.v2.core.domain import to_json_value
from autosaddler.v2.prompting.models import ToolCall
from autosaddler.v2.providers.copilot import CopilotProviderConfig, _copilot_usage

from ..agent import EditorResult
from ..io import append_jsonl
from .copilot_state import client_storage_options
from .repair_budget import RepairBudgetExceeded


class CopilotRoundReservations:
    """Account for observed SDK turns and reject unreserved usage events.

    The initial turn is charged before send. Later turn-start events are one-way
    SDK notifications, so their model request may already be in flight. Excess
    turns abort the session and prohibit further tool work or patch acceptance.
    """

    def __init__(self, budget):
        if not budget.attempt_id:
            raise RepairBudgetExceeded('Copilot requires an active repair attempt')
        self.budget = budget
        self.attempt_id = budget.attempt_id
        self.initial_reserved = False
        self.turns = set()
        self.used_turns = set()
        self.usage_events = set()
        self.current_turn = None

    def _token(self, *parts):
        return json.dumps(['copilot', self.attempt_id, *parts], separators=(',', ':'))

    def reserve_initial(self):
        self.budget.charge('round', token=self._token('initial'))
        self.initial_reserved = True

    def start(self, turn_id):
        if not isinstance(turn_id, str) or not turn_id or not self.initial_reserved:
            raise RepairBudgetExceeded('Copilot round has no reserved stable identity')
        if turn_id in self.turns:
            return False
        if self.turns:
            self.budget.charge('round', token=self._token('turn', turn_id))
        self.turns.add(turn_id)
        self.current_turn = turn_id
        return True

    def usage(self, event_id):
        if not isinstance(event_id, str) or not event_id:
            raise RepairBudgetExceeded('Copilot usage has no stable event identity')
        if event_id in self.usage_events:
            return False
        if self.current_turn is None or self.current_turn in self.used_turns:
            raise RepairBudgetExceeded('Copilot usage has no unused round reservation')
        self.usage_events.add(event_id)
        self.used_turns.add(self.current_turn)
        return True


async def run_copilot(config, content, tools, trace, prompt, deadline, usage, calls, observer=None):
    from copilot import CopilotClient, RuntimeConnection, Tool, ToolResult
    from copilot.generated.rpc import PermissionDecisionReject
    from copilot.generated.session_events import SessionEventType

    executable = shutil.which("copilot")
    if not executable:
        raise RuntimeError("Copilot CLI is not installed")
    workspace = trace.parent / "copilot-workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    stop = asyncio.Event()
    state = {"status": "completed", "summary": "", "rounds": 0, "budget_error": None}
    repair_budget = getattr(tools, 'repair_budget', None)
    reservations = CopilotRoundReservations(repair_budget) if repair_budget is not None else None
    provider_config = CopilotProviderConfig(
        model=config.model, reasoning_effort=config.reasoning_effort
    )
    schemas = [to_json_value(item["function"]) for item in tools.schemas]
    allowed = {item["name"] for item in schemas}

    def fail_budget(error):
        state['budget_error'] = state['budget_error'] or error
        state['status'] = 'budget_exhausted'
        stop.set()

    def handle_event(event):
        value = asdict(event) if is_dataclass(event) else {"event": str(event)}
        append_jsonl(
            trace, {"event": "copilot_event", "data": json.loads(json.dumps(value, default=str))}
        )
        if state['budget_error'] is not None:
            return
        if reservations is not None:
            try:
                if event.type == SessionEventType.ASSISTANT_TURN_START:
                    reservations.start(getattr(event.data, 'turn_id', None))
                elif event.type == SessionEventType.ASSISTANT_USAGE:
                    event_id = getattr(event, 'id', None)
                    if not reservations.usage(str(event_id) if event_id is not None else None):
                        return
            except RepairBudgetExceeded as error:
                fail_budget(error)
                return
        if event.type == SessionEventType.ASSISTANT_USAGE:
            entry = _copilot_usage(event.data, provider_config)
            usage.append(entry)
            if observer:
                observer(entry)
            state["rounds"] += 1
            if state["rounds"] >= config.max_rounds:
                state["status"] = "max_rounds"
                stop.set()
        elif event.type == SessionEventType.ASSISTANT_MESSAGE:
            state["summary"] = getattr(event.data, "content", "") or state["summary"]

    async def dispatch(invocation):
        name, arguments = invocation.tool_name, invocation.arguments
        if state['budget_error'] is not None:
            return ToolResult(text_result_for_llm=str(state['budget_error']), result_type='failure')
        if name not in allowed:
            return ToolResult(text_result_for_llm="Unavailable tool", result_type="failure")
        if time.monotonic() >= deadline:
            state["status"] = "timeout"
            stop.set()
            return ToolResult(
                text_result_for_llm="Session deadline exceeded", result_type="failure"
            )
        arguments = arguments if isinstance(arguments, dict) else None
        calls.append(ToolCall(name, arguments or {}))
        append_jsonl(trace, {"event": "tool_request", "name": name, "arguments": arguments})
        try:
            result = tools.dispatch(name, arguments)
        except RepairBudgetExceeded as error:
            fail_budget(error)
            return ToolResult(text_result_for_llm=str(error), result_type='failure')
        append_jsonl(trace, {"event": "tool_result", "name": name, "result": result})
        if getattr(tools, "submitted", False):
            state["status"] = "completed"
            state["summary"] = tools.submission_reason
            stop.set()
        elif tools.tool_calls >= config.max_tool_calls:
            state["status"] = "max_tool_calls"
            stop.set()
        return ToolResult(text_result_for_llm=json.dumps(result, ensure_ascii=False))

    custom_tools = [
        Tool(
            name=item["name"],
            description=item["description"],
            parameters=item["parameters"],
            handler=dispatch,
            skip_permission=True,
            defer="never",
        )
        for item in schemas
    ]
    client = CopilotClient(
        connection=RuntimeConnection.for_stdio(path=executable, args=("--no-auto-update",)),
        working_directory=str(workspace),
        **client_storage_options(workspace),
    )
    sender = stopper = session = None
    append_jsonl(
        trace,
        {
            "event": "start",
            "transport": "copilot_sdk",
            "requested_model": config.model,
            "system_prompt": prompt,
            "user_content": content,
            "available_tools": sorted(allowed),
        },
    )
    try:
        await client.start()
        session = await client.create_session(
            model=config.model,
            reasoning_effort=config.reasoning_effort,
            tools=custom_tools,
            available_tools=sorted(allowed),
            on_permission_request=lambda *_: PermissionDecisionReject(
                feedback="Only the explicitly registered numerical editing tools are allowed."
            ),
            system_message={"mode": "replace", "content": prompt},
            working_directory=str(workspace),
            skip_custom_instructions=True,
            enable_config_discovery=False,
            skip_embedding_retrieval=True,
            memory={"enabled": False},
            enable_skills=False,
            enable_session_store=False,
            enable_host_git_operations=False,
            enable_file_hooks=False,
            manage_schedule_enabled=False,
            enable_on_demand_instruction_discovery=False,
            infinite_sessions={"enabled": False},
            mcp_servers={},
        )
        session.on(handle_event)
        text = "\n\n".join(part["text"] for part in content if part["type"] == "text")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Copilot setup exhausted the session deadline")
        # LRP calls block inside tool dispatch and extend the shared active deadline.
        # Keep a finite SDK transport ceiling; enforce the active editor budget below.
        transport_timeout = 7 * 86400 if hasattr(deadline, 'extend') else remaining
        if reservations is not None:
            reservations.reserve_initial()
        sender = asyncio.create_task(session.send_and_wait(text, timeout=transport_timeout))
        stopper = asyncio.create_task(stop.wait())
        done = set()
        while not done:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, _ = await asyncio.wait(
                (sender, stopper), timeout=min(remaining, 30), return_when=asyncio.FIRST_COMPLETED
            )
        if state['budget_error'] is not None:
            try:
                await session.abort()
            finally:
                raise state['budget_error']
        if sender in done:
            response = await sender
            if response:
                state["summary"] = response.data.content or state["summary"]
        else:
            if stopper not in done:
                state["status"] = "timeout"
            await session.abort()
        if time.monotonic() >= deadline:
            state["status"] = "timeout"
        result = EditorResult(
            state["status"],
            state["summary"],
            state["rounds"],
            tools.tool_calls,
            tools.forward_passes,
        )
        append_jsonl(trace, {"event": "finished", **result.to_dict()})
        return result
    finally:
        for task in (sender, stopper):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in (sender, stopper) if task), return_exceptions=True)
        await client.stop()
