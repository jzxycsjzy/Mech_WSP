"""Durable caps must reject work before a retry can repeat it."""
import asyncio
import importlib
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def budget_api():
    try:
        return importlib.import_module('lrp_editing.evolution.repair_budget')
    except ModuleNotFoundError:
        pytest.fail('Durable repair budget is not implemented')


IDENTITY = {'transaction_id': 'case-17-parent-A', 'parent': 'parent-A', 'case': 'case-17'}
CAPS = {'tool': 9, 'forward': 4, 'round': 3, 'write': None, 'active_seconds': 60.0}


def test_retry_keeps_charges_and_stable_tokens_cannot_double_spend(tmp_path):
    api = budget_api()
    path = tmp_path / 'budget.json'
    first = api.RepairBudget(path, IDENTITY, CAPS)
    first.charge('forward', 2)
    first.charge('round', token='stable-turn-1')
    resumed = api.RepairBudget(path, IDENTITY, CAPS)
    resumed.charge('round', token='stable-turn-1')
    assert resumed.spent('round') == 1
    assert resumed.remaining('forward') == 2
    with pytest.raises(api.RepairBudgetExceeded):
        resumed.charge('forward', 3)
    assert resumed.spent('forward') == 2
    with pytest.raises(ValueError, match='token'):
        resumed.charge('tool', token='stable-turn-1')


@pytest.mark.parametrize('change', ['caps', 'identity', 'corruption'])
def test_configuration_drift_or_corruption_never_restarts_a_budget(tmp_path, change):
    api = budget_api()
    path = tmp_path / 'budget.json'
    api.RepairBudget(path, IDENTITY, CAPS).charge('tool', 4)
    identity, caps = dict(IDENTITY), dict(CAPS)
    if change == 'caps':
        caps['tool'] = 999
    elif change == 'identity':
        identity['parent'] = 'another-parent'
    else:
        path.write_text('{broken')
    with pytest.raises(ValueError):
        api.RepairBudget(path, identity, caps)


def test_optional_write_cap_has_no_hidden_default_and_invalid_charges_are_rejected(tmp_path):
    api = budget_api()
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, CAPS)
    budget.charge('write', 25)
    assert budget.spent('write') == 25 and budget.remaining('write') is None
    for kind, amount in [('tool', -1), ('tool', True), ('forward', 0), ('round', 1.5), ('bogus', 1)]:
        with pytest.raises(ValueError):
            budget.charge(kind, amount)
    assert budget.spent('tool') == 0


def test_active_time_and_lrp_credit_survive_clean_retries(tmp_path):
    api = budget_api()
    now = [100.0]
    clock = lambda: now[0]
    path = tmp_path / 'budget.json'
    budget = api.RepairBudget(path, IDENTITY, CAPS, clock=clock)
    deadline = budget.begin_attempt('attempt-1')
    now[0] += 12
    deadline.extend(8)
    assert deadline - now[0] == pytest.approx(56)
    assert budget.spent('active_seconds') == pytest.approx(4)
    budget.finish_attempt()
    resumed = api.RepairBudget(path, IDENTITY, CAPS, clock=clock)
    assert resumed.remaining('active_seconds') == pytest.approx(56)
    second = resumed.begin_attempt('attempt-2')
    now[0] += 6
    assert second - now[0] == pytest.approx(50)
    resumed.finish_attempt()
    assert resumed.spent('active_seconds') == pytest.approx(10)
    assert json.loads(path.read_text())['attempt_count'] == 2


def test_pending_crash_does_not_grant_another_active_time_allowance(tmp_path):
    api = budget_api()
    path = tmp_path / 'budget.json'
    first = api.RepairBudget(path, IDENTITY, CAPS)
    first.begin_attempt('interrupted')
    first.charge('tool')
    recovered = api.RepairBudget(path, IDENTITY, CAPS)
    with pytest.raises(api.RepairBudgetExceeded):
        recovered.begin_attempt('retry')
    assert recovered.remaining('active_seconds') == 0
    assert recovered.spent('tool') == 1


def test_concurrent_instances_cannot_overrun_a_shared_cap(tmp_path):
    api = budget_api()
    path = tmp_path / 'budget.json'
    caps = {**CAPS, 'tool': 7}
    api.RepairBudget(path, IDENTITY, caps)

    def attempt(_):
        budget = api.RepairBudget(path, IDENTITY, caps)
        try:
            budget.charge('tool')
            return True
        except api.RepairBudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(attempt, range(16))) == 7
    assert api.RepairBudget(path, IDENTITY, caps).spent('tool') == 7


def test_deadline_credit_cannot_fabricate_unelapsed_time(tmp_path):
    api = budget_api()
    now = [10.0]
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, CAPS, clock=lambda: now[0])
    deadline = budget.begin_attempt()
    with pytest.raises(ValueError):
        deadline.extend(5)
    budget.finish_attempt()
    assert budget.remaining('active_seconds') == 60


def test_missing_durable_ledger_does_not_restart_existing_transaction(tmp_path):
    api = budget_api()
    path = tmp_path / 'budget.json'
    api.RepairBudget(path, IDENTITY, CAPS).charge('tool', 4)
    path.unlink()
    with pytest.raises(ValueError, match='missing'):
        api.RepairBudget(path, IDENTITY, CAPS)


def test_copilot_turn_reservations_precharge_and_deduplicate_usage(tmp_path):
    api = budget_api()
    module = importlib.import_module('lrp_editing.evolution.copilot_editor')
    assert hasattr(module, 'CopilotRoundReservations'), 'Copilot durable round reservations missing'
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, {**CAPS, 'round': 2})
    budget.begin_attempt('copilot-attempt')
    rounds = module.CopilotRoundReservations(budget)
    rounds.reserve_initial()
    assert budget.spent('round') == 1
    assert rounds.start('0')
    assert rounds.usage('usage-event-0')
    assert not rounds.usage('usage-event-0')
    assert not rounds.start('0')
    assert rounds.start('1')
    assert budget.spent('round') == 2
    assert rounds.usage('usage-event-1')
    with pytest.raises(api.RepairBudgetExceeded):
        rounds.start('2')
    assert budget.spent('round') == 2
    budget.finish_attempt()


def test_copilot_cannot_proceed_with_unknown_round_identity(tmp_path):
    api = budget_api()
    module = importlib.import_module('lrp_editing.evolution.copilot_editor')
    assert hasattr(module, 'CopilotRoundReservations'), 'Copilot durable round reservations missing'
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, CAPS)
    budget.begin_attempt('copilot-attempt')
    rounds = module.CopilotRoundReservations(budget)
    rounds.reserve_initial()
    with pytest.raises(api.RepairBudgetExceeded):
        rounds.usage('usage-without-start')
    with pytest.raises(api.RepairBudgetExceeded):
        rounds.start(None)
    budget.finish_attempt()


def copilot_fixture(monkeypatch, budget, script, dispatch=None):
    """Replace only the external SDK connection; run editor callbacks for real."""
    import copilot
    from copilot.generated.session_events import SessionEventType
    from lrp_editing.evolution import copilot_editor

    observed = {'send_charges': [], 'dispatched': [], 'aborted': False}
    monkeypatch.delenv('LRP_COPILOT_CONFIG_SOURCE', raising=False)
    monkeypatch.setattr(copilot_editor.shutil, 'which', lambda _: '/unused/copilot')

    class Session:
        def on(self, handler):
            self.handle_event = handler

        async def send_and_wait(self, text, timeout):
            observed['send_charges'].append(budget.spent('round'))
            for kind, identity in script:
                if kind == 'tool':
                    await self.handler(SimpleNamespace(tool_name='write', arguments={}))
                else:
                    data = (SimpleNamespace(turn_id=identity, interaction_id='interaction')
                            if kind == 'start' else SimpleNamespace(input_tokens=2,
                            output_tokens=1, model='gpt-6-astra', initiator='agent'))
                    event_type = (SessionEventType.ASSISTANT_TURN_START if kind == 'start'
                                  else SessionEventType.ASSISTANT_USAGE)
                    event_id = uuid.uuid5(uuid.NAMESPACE_URL, identity)
                    self.handle_event(SimpleNamespace(type=event_type, id=event_id, data=data))
            return None

        async def abort(self):
            observed['aborted'] = True

    class Client:
        def __init__(self, **kwargs):
            self.session = Session()

        async def start(self):
            pass

        async def create_session(self, **kwargs):
            self.session.handler = kwargs['tools'][0].handler
            return self.session

        async def stop(self):
            pass

    monkeypatch.setattr(copilot, 'CopilotClient', Client)

    def perform(name, arguments):
        if dispatch:
            dispatch(name, arguments)
        observed['dispatched'].append(name)
        return {'ok': True}

    tools = SimpleNamespace(repair_budget=budget, schemas=[{'function': {
        'name': 'write', 'description': 'test tool', 'parameters': {'type': 'object'}}}],
        tool_calls=0, forward_passes=0, dispatch=perform)
    return copilot_editor.run_copilot, tools, observed


@pytest.mark.parametrize('round_cap,script', [
    (0, [('start', '0'), ('tool', None)]),
    (1, [('start', '0'), ('usage', 'usage-0'), ('start', '1'), ('tool', None)]),
    (3, [('usage', 'unreserved'), ('tool', None)]),
])
def test_copilot_budget_callback_errors_stop_tools_and_reach_provider(
        monkeypatch, tmp_path, round_cap, script):
    api = budget_api()
    from lrp_editing.config import EditorConfig
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, {**CAPS, 'round': round_cap})
    deadline = budget.begin_attempt('copilot-budget')
    run, tools, observed = copilot_fixture(monkeypatch, budget, script)
    with pytest.raises(api.RepairBudgetExceeded):
        asyncio.run(run(EditorConfig(), [], tools, tmp_path / 'trace.jsonl', 'prompt',
                        deadline, [], []))
    assert not observed['dispatched']
    assert observed['send_charges'] == ([] if round_cap == 0 else [1])
    if round_cap:
        assert observed['aborted']
    budget.finish_attempt()


def test_copilot_duplicate_usage_is_recorded_once_and_next_turn_is_precharged(monkeypatch, tmp_path):
    api = budget_api()
    from lrp_editing.config import EditorConfig
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, CAPS)
    deadline = budget.begin_attempt('copilot-success')
    script = [('start', '0'), ('usage', 'usage-0'), ('usage', 'usage-0'),
              ('start', '1'), ('usage', 'usage-1')]
    run, tools, observed = copilot_fixture(monkeypatch, budget, script)
    usage = []
    result = asyncio.run(run(EditorConfig(), [], tools, tmp_path / 'trace.jsonl', 'prompt',
                            deadline, usage, []))
    assert observed['send_charges'] == [1]
    assert budget.spent('round') == 2
    assert result.rounds == len(usage) == 2
    budget.finish_attempt()


def test_copilot_tool_budget_error_aborts_and_blocks_following_tools(monkeypatch, tmp_path):
    api = budget_api()
    from lrp_editing.config import EditorConfig
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, {**CAPS, 'tool': 0})
    deadline = budget.begin_attempt('copilot-tools')
    run, tools, observed = copilot_fixture(monkeypatch, budget,
        [('start', '0'), ('tool', None), ('tool', None)],
        dispatch=lambda *_: budget.charge('tool'))
    with pytest.raises(api.RepairBudgetExceeded):
        asyncio.run(run(EditorConfig(), [], tools, tmp_path / 'trace.jsonl', 'prompt',
                        deadline, [], []))
    assert not observed['dispatched']
    assert observed['aborted']
    budget.finish_attempt()


def test_write_cap_rejects_before_weight_commit_and_reset_does_not_refund(tmp_path):
    api = budget_api()
    from lrp_editing.config import WeightConfig
    from lrp_editing.mechanism import install
    from lrp_editing.weights import WeightStore

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.down_proj = torch.nn.Linear(2, 2, bias=False)
    model.model.layers = torch.nn.ModuleList([layer])
    name = 'model.layers.0.mlp.down_proj.weight'
    store = WeightStore(model, 'synthetic', tmp_path / 'weights', WeightConfig())
    original = model.get_parameter(name).detach().clone()
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    np.save(inputs / 'analysis_delta.npy', np.ones((2, 1), dtype=np.float32))
    budget = api.RepairBudget(tmp_path / 'budget.json', IDENTITY, {**CAPS, 'write': 1})
    tools = SimpleNamespace(weights=store, schemas=[], repair_budget=budget,
        workspace=SimpleNamespace(inputs=inputs, _name=lambda x: x, _rpc=lambda x: {}),
        functions={'get_case': lambda **kw: {}, 'evaluate_cases': lambda **kw: {}})
    install(tools, 'astra')
    ref = tools.functions['get_case'](case_id='target')['mechanism_evidence_ref']
    tools.functions['declare_patch']('p', name, [0], 'delta', [1, 2],
        'mechanism', 'alternative', 'prediction', 'falsifier', 'preserve', [ref])
    tools.functions['write_dose']('p', 1)
    assert not torch.equal(model.get_parameter(name), original)
    store.reset()
    with pytest.raises(api.RepairBudgetExceeded):
        tools.functions['write_dose']('p', 2)
    assert torch.equal(model.get_parameter(name), original)
    assert budget.spent('write') == 1


def test_openai_round_is_charged_before_network_and_not_reset_on_retry(dataset, tmp_path):
    api = budget_api()
    from lrp_editing.agent import OpenAIEditor
    from lrp_editing.config import EditorConfig
    from lrp_editing.smoke import ScriptedClient
    from test_pipeline_tools import make_tools

    class Client(ScriptedClient):
        requests = 0

        def create(self, **kwargs):
            self.requests += 1
            return super().create(**kwargs)

    client = Client([{'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'call1', 'type': 'function', 'function': {'name': 'list_weights', 'arguments': '{}'}}]}])
    tools = make_tools(dataset, tmp_path)
    path = tmp_path / 'budget.json'
    tools.repair_budget = api.RepairBudget(path, IDENTITY, {**CAPS, 'round': 1})
    with pytest.raises(api.RepairBudgetExceeded):
        OpenAIEditor(EditorConfig(), client).run([], tools, tmp_path / 'first.jsonl')
    assert client.requests == 1
    tools.repair_budget = api.RepairBudget(path, IDENTITY, {**CAPS, 'round': 1})
    with pytest.raises(api.RepairBudgetExceeded):
        OpenAIEditor(EditorConfig(), client).run([], tools, tmp_path / 'retry.jsonl')
    assert client.requests == 1
