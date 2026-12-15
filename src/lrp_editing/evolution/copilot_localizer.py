"""Single-model structured localization over the existing project-local Copilot SDK."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

MODEL = 'gpt-6-astra'


def serialize_usage(value):
    from autosaddler.v2.core.domain import to_json_value
    return to_json_value(value)


def parse_vote_response(stage, text, payload, response_key, valid_choice):
    raw = json.loads(text)
    if not isinstance(raw, dict) or set(raw) != {response_key, 'explanation'}:
        raise ValueError('Localizer must return exactly the choice and explanation')
    choice, explanation = raw[response_key], raw['explanation']
    if type(choice) is not int or not valid_choice(choice):
        raise ValueError('Localizer choice is outside the actual supplied token table')
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError('Localizer explanation is required')
    result = dict(stage=stage, models=[MODEL], winner=choice, winner_votes=1,
        winner_explanation=explanation, votes={str(choice):1}, valid_votes=1,
        consensus=False, selection_rule='single_astra_localizer',
        results=[dict(model=MODEL, choice=choice, explanation=explanation)])
    if stage == 'contrast_vote':
        candidate = None if choice == -1 else payload['candidates'][choice]
        result['effective_decision'] = dict(
            outcome='abstained' if candidate is None else 'concrete',
            vote_pattern='single_model', selection_rule='single_astra_localizer',
            primary_model=MODEL, deciding_model=MODEL, explanation=explanation,
            rank=choice, token_id=candidate['token_id'] if candidate else None,
            support=1, failed_models=[], eos_offer=payload['eos_offer'])
    return result


class CopilotLocalizer:
    def __init__(self, workspace, audit_path):
        self.workspace, self.audit_path = Path(workspace), Path(audit_path)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def vote(self, stage, prompt, payload, response_key, valid_choice):
        # Attribution is called synchronously inside the editor's asyncio loop.
        # An isolated loop/thread avoids nesting asyncio.run in that loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            text = pool.submit(lambda: asyncio.run(self._request(stage, prompt, payload))).result()
        return parse_vote_response(stage, text, payload, response_key, valid_choice)

    async def _request(self, stage, prompt, payload):
        from copilot import CopilotClient, RuntimeConnection
        from copilot.generated.rpc import PermissionDecisionReject
        from copilot.generated.session_events import SessionEventType
        from autosaddler.v2.providers.copilot import CopilotProviderConfig, _copilot_usage
        from .copilot_state import client_storage_options
        from ..io import append_jsonl

        executable = shutil.which('copilot')
        if not executable:
            raise RuntimeError('Copilot CLI unavailable for live localization')
        request = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256((stage+'\n'+prompt+'\n'+request).encode()).hexdigest()
        workspace = self.workspace / key
        workspace.mkdir(exist_ok=True)
        started = time.monotonic()
        usage = []
        config = CopilotProviderConfig(model=MODEL, reasoning_effort='xhigh')
        def observe(event):
            if event.type == SessionEventType.ASSISTANT_USAGE:
                entry = serialize_usage(_copilot_usage(event.data, config))
                usage.append(entry)
                append_jsonl(self.audit_path, dict(event='localizer_usage', stage=stage,
                    request_sha256=key, at=datetime.now(timezone.utc).isoformat(), usage=entry))
        client = CopilotClient(connection=RuntimeConnection.for_stdio(path=executable,
            args=('--no-auto-update',)), working_directory=str(workspace),
            **client_storage_options(workspace))
        append_jsonl(self.audit_path, dict(event='localizer_started', stage=stage,
            request_sha256=key, model=MODEL, reasoning_effort='xhigh',
            at=datetime.now(timezone.utc).isoformat()))
        try:
            await client.start()
            session = await client.create_session(model=MODEL, reasoning_effort='xhigh',
                tools=[], available_tools=[], working_directory=str(workspace),
                on_permission_request=lambda *_: PermissionDecisionReject(feedback='Return structured localization only.'),
                system_message={'mode':'replace','content':prompt+'\nReturn a single JSON object, without Markdown fences.'},
                skip_custom_instructions=True, enable_config_discovery=False,
                skip_embedding_retrieval=True, memory={'enabled':False}, enable_skills=False,
                enable_session_store=False, enable_host_git_operations=False,
                enable_file_hooks=False, manage_schedule_enabled=False,
                enable_on_demand_instruction_discovery=False,
                infinite_sessions={'enabled':False}, mcp_servers={})
            session.on(observe)
            response = await session.send_and_wait(request, timeout=900)
            text = response.data.content if response else ''
            if not isinstance(text,str) or not text.strip():
                raise ValueError('Live localizer returned no content')
            (workspace/'response.json.txt').write_text(text, encoding='utf-8')
            append_jsonl(self.audit_path, dict(event='localizer_completed', stage=stage,
                request_sha256=key, seconds=time.monotonic()-started,
                usage_incomplete=not usage, at=datetime.now(timezone.utc).isoformat()))
            return text
        except Exception as error:
            append_jsonl(self.audit_path, dict(event='localizer_failed', stage=stage,
                request_sha256=key, error_type=type(error).__name__,
                seconds=time.monotonic()-started, at=datetime.now(timezone.utc).isoformat()))
            raise
        finally:
            await client.stop()
