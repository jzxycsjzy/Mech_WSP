import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
from openai import OpenAI

from lrp_editing.config import Config, DataConfig, EditorConfig, WeightConfig
from lrp_editing.data import Dataset
from lrp_editing.evaluation import Generation, Score
from lrp_editing.evolution.settings import (
    EvolutionSettings,
    prepare,
    split_dataset,
    validate_prepared,
    write_json4,
)
from lrp_editing.evolution.upstream import activate
from lrp_editing.weights import WeightStore

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/AutoSaddler"
TRAIN_IDS = tuple(f"train-{i}" for i in range(21))


@pytest.fixture
def api():
    if sys.version_info < (3, 12) or not UPSTREAM.is_dir():
        pytest.skip("Optional integration requires Python 3.12 and the local AutoSaddler checkout")
    pytest.importorskip("jsonschema")
    pytest.importorskip("yaml")
    activate(UPSTREAM)
    from autosaddler.v2.core.domain import Cost
    from autosaddler.v2.core.ports import CompositionPlan, MutationContext, MutationOutcome
    from autosaddler.v2.prompting.models import SessionRequest, SessionResult

    from lrp_editing.evolution.provider import AstraProvider
    from lrp_editing.evolution.runtime import EditingHost

    return SimpleNamespace(
        Cost=Cost,
        CompositionPlan=CompositionPlan,
        MutationContext=MutationContext,
        MutationOutcome=MutationOutcome,
        SessionRequest=SessionRequest,
        SessionResult=SessionResult,
        AstraProvider=AstraProvider,
        EditingHost=EditingHost,
    )


def create_data(path, extra=4):
    rows = []
    for case_id in (*TRAIN_IDS, *(f"extra-{i}" for i in range(extra))):
        prefix = "PRIVATE_DEV_TEST" if case_id.startswith("extra") else "TRAIN"
        rows.append(
            {
                "key": case_id,
                "prompt": f"{prefix} {case_id}: say PASS.",
                "instruction_id_list": ["synthetic:pass"],
                "kwargs": [{}],
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return Dataset.load(path)


class TinyBackend:
    identity = "synthetic-only"

    def __init__(self):
        self.model = torch.nn.Linear(len(TRAIN_IDS), 1, bias=False)
        with torch.no_grad():
            self.model.weight.zero_()
        self.calls = []

    def generate(self, cases):
        self.calls.extend(case.case_id for case in cases)
        outputs = []
        for case in cases:
            if case.case_id in TRAIN_IDS:
                passed = self.model.weight[0, TRAIN_IDS.index(case.case_id)].item() > 0
            else:
                passed = bool((self.model.weight > 0).all())
            text = "PASS" if passed else "FAIL"
            outputs.append(Generation(case.case_id, text, text, 1, "eos"))
        return outputs

    def reload_weights(self, revision):
        return {"revision": revision}


class TinyEvaluator:
    def score(self, case, response):
        passed = response == "PASS"
        return Score((passed,), (passed,))


@pytest.fixture
def host(api, tmp_path):
    dataset = create_data(tmp_path / "input.jsonl")
    config = Config(
        data=DataConfig(path=str(dataset.source), edit_case_ids=TRAIN_IDS),
        editor=EditorConfig(max_cases_per_pass=3),
        weights=WeightConfig(),
    )
    settings = EvolutionSettings(
        config_path=tmp_path / "config.json",
        editing=config,
        autosaddler_root=UPSTREAM,
        manifest_path=tmp_path / "manifest.json",
        run_root=tmp_path / "runs",
        artifact_root=None,
        epochs=2,
        batch_size=3,
        seed=42,
        threads=1,
        session_timeout_seconds=120,
        session_retries=0,
    )
    manifest = {
        "splits": {
            "train": list(TRAIN_IDS),
            "development": ["extra-0", "extra-1"],
            "test": ["extra-2", "extra-3"],
        },
        "source_hashes": {},
    }
    return api.EditingHost(
        settings, manifest, tmp_path / "runs/tiny", TinyBackend(), TinyEvaluator()
    )


def child_from_current(api, host, parent, iteration):
    values = host.space.capture()
    original = host.space.components(parent.candidate_id)
    session = host.space.begin_mutation(
        parent,
        api.MutationContext(iteration, "test", None, host.store.run_dir / f"mutation-{iteration}"),
    )
    result = api.SessionResult(
        "completed",
        {"updates": {name: value for name, value in values.items() if value != original[name]}},
        "",
        (),
        (),
        api.Cost(),
    )
    host.space.apply_mutation(session, api.MutationOutcome(result, None))
    return host.space.finalize(session)


class ScriptedEvolution:
    def __init__(self, api, host, reject_first=False):
        self.api, self.host = api, host
        self.requests = []
        self.reject_first = reject_first

    async def run(self, request):
        self.requests.append(request)
        context = json.loads(request.spec.workspace_files["session_context.json"])
        assert "PRIVATE_DEV_TEST" not in request.spec.workspace_files["session_context.json"]
        if request.spec.kind == "evolve":
            value = {
                "schema_version": "autosaddler-evolution/v1",
                "parent_ids": [context["candidate_ids"][-1]],
                "component_sources": {},
                "rationale": "Continue the latest accepted lineage.",
            }
        elif request.spec.kind == "reflect":
            assert context["training_outputs"]["train_after"]
            value = {
                "schema_version": "autosaddler-reflection/v1",
                "lessons": [
                    {
                        "scope": "component",
                        "statement": "Preserve previous successful coordinates.",
                        "evidence_case_ids": context["train_case_ids"],
                    }
                ],
            }
        else:
            host = self.host
            parent_id = context["candidate_ids"][0]
            host.space.checkout(parent_id)
            parent = host.space.components(parent_id)
            for case_id in context["train_case_ids"]:
                index = TRAIN_IDS.index(case_id)
                host.weights.edit_weight(
                    "weight",
                    "set",
                    -1.0 if self.reject_first and context["iteration"] == 0 else 1.0,
                    "synthetic-only update",
                    [[0, 1], [index, index + 1]],
                )
            values = host.space.capture()
            value = {
                "schema_version": "autosaddler-diagnosis-patch/v1",
                "updates": {key: item for key, item in values.items() if item != parent[key]},
                "diagnosis": "Synthetic deterministic coordinate update; no LLM called.",
            }
        return self.api.SessionResult(
            "completed", value, json.dumps(value), (), (), self.api.Cost()
        )


def test_prepare_check_do_not_load_models_and_detect_drift(monkeypatch, tmp_path, host):
    from lrp_editing.evolution import settings as module
    from lrp_editing.evolution.runner import execute

    settings = replace(host.settings, manifest_path=tmp_path / "manifest.json")
    monkeypatch.setattr("lrp_editing.evolution.runner.load_settings", lambda _: settings)

    def forbidden(*args, **kwargs):
        pytest.fail("Preparation must not instantiate a model")

    monkeypatch.setattr("lrp_editing.evolution.runtime.build_backend", forbidden)
    original = module.prepared_manifest
    # Avoid repeatedly hashing large model files in a unit test; preserve resolved settings/splits.
    manifest = {
        "settings": settings.resolved(),
        "splits": split_dataset(host.dataset, TRAIN_IDS, 42, 2),
        "counts": {"train": 21, "development": 2, "test": 2},
    }
    monkeypatch.setattr(module, "prepared_manifest", lambda _: manifest)
    assert execute("unused", action="prepare")["experiment_started"] is False
    assert execute("unused", action="check")["experiment_started"] is False
    assert prepare(settings) == validate_prepared(settings)
    manifest["settings"]["seed"] = 99
    with pytest.raises(ValueError, match="changed"):
        validate_prepared(settings)
    monkeypatch.setattr(module, "prepared_manifest", original)


def test_two_epochs_native_engine_reflection_test_isolation_and_resume(api, host):
    provider = ScriptedEvolution(api, host)
    result = host.build_engine(provider).run()
    assert result.iterations == 14 and result.test_score == 1
    batches = host.store.events_of_type("BatchSampled")
    for epoch in range(2):
        selected = [
            item
            for batch in batches[epoch * 7 : (epoch + 1) * 7]
            for item in batch.payload["case_ids"]
        ]
        assert sorted(selected) == sorted(TRAIN_IDS)
    assert host.store.events_of_type("ExtensionStateChanged")
    assert host.store.events_of_type("EvolutionRecorded")
    events = host.store.events()
    assert next(e.sequence for e in events if e.event_type == "OptimizationCompleted") < next(
        e.sequence for e in events if e.event_type == "TestEvaluationStarted"
    )
    assert not list((host.store.run_dir / "evidence").glob("*test*"))
    exported = host.space.export_selected(result.selected_candidate_id)
    fresh = TinyBackend()
    restored = WeightStore(
        fresh.model, fresh.identity, host.store.run_dir / "reload", WeightConfig()
    )
    restored.load_checkpoint(Path(exported["checkpoint"]))
    assert bool((fresh.model.weight == 1).all())
    host.weights.reset()
    assert bool((host.backend.model.weight == 0).all())
    resumed_host = api.EditingHost(
        host.settings, host.manifest, host.store.run_dir, TinyBackend(), TinyEvaluator()
    )
    resumed_provider = ScriptedEvolution(api, resumed_host)
    resumed = resumed_host.build_engine(resumed_provider).run()
    assert resumed == result
    assert not resumed_host.backend.calls and not resumed_provider.requests
    for path in host.store.run_dir.rglob("*.json"):
        value = json.loads(path.read_text())
        assert path.read_text() == json.dumps(value, ensure_ascii=False, indent=4) + "\n", path
    # Mutating a resolved source is rejected, not silently mixed into the resumed run.
    with pytest.raises(ValueError, match="changed on resume"):
        host.store.initialize(
            resolved_config={**host.settings.resolved(), "seed": 99}, resolved_entities={}
        )


def test_frozen_tail_plan_runs_complete_epoch_and_replays_without_resampling(api, host):
    plan = tuple(tuple(TRAIN_IDS[i:i + 3]) for i in range(0, 18, 3)) + (
        tuple(TRAIN_IDS[18:20]), tuple(TRAIN_IDS[20:]),
    )
    host.settings = replace(host.settings, epochs=1, training_batches=plan)
    provider = ScriptedEvolution(api, host)
    result = host.build_engine(provider).run()
    assert result.iterations == 8 and result.test_score == 1
    batches = host.store.events_of_type("BatchSampled")
    assert [tuple(event.payload["case_ids"]) for event in batches] == list(plan)
    assert [key for batch in batches for key in batch.payload["case_ids"]] == list(TRAIN_IDS)
    events = host.store.events()
    assert next(e.sequence for e in events if e.event_type == "OptimizationCompleted") < next(
        e.sequence for e in events if e.event_type == "TestEvaluationStarted"
    )
    resumed = api.EditingHost(
        host.settings, host.manifest, host.store.run_dir, TinyBackend(), TinyEvaluator()
    )
    resumed_provider = ScriptedEvolution(api, resumed)
    assert resumed.build_engine(resumed_provider).run() == result
    assert not resumed.backend.calls and not resumed_provider.requests


@pytest.mark.parametrize("editor_transport", ["copilot", "openai"])
def test_online_engine_startup_records_copilot_dependency_without_azure(
    api, host, monkeypatch, editor_transport
):
    from importlib.metadata import PackageNotFoundError

    accepted_packages = []

    def installed_version(package):
        if package.startswith("azure-identity"):
            raise PackageNotFoundError(package)
        accepted_packages.append(package)
        return "test-version"

    monkeypatch.setattr("lrp_editing.evolution.runtime.importlib.metadata.version", installed_version)
    host.settings = replace(
        host.settings,
        editor_transport=editor_transport,
        online_attribution={
            "device": "cpu",
            "max_tokens": 64,
            "chunk_size": 1,
            "timeout_seconds": 30,
            "vote_provider": "copilot_sdk",
            "all_cases": True,
            "fresh_edited_objectives": True,
        },
    )

    host.build_engine(ScriptedEvolution(api, host))

    runtime = json.loads((host.store.run_dir / "resolved/runtime.json").read_text())
    assert "github-copilot-sdk" in runtime["packages"], accepted_packages


def test_declined_edits_still_reflected_but_not_eligible_parents(api, host):
    provider = ScriptedEvolution(api, host, reject_first=True)
    result = host.build_engine(provider).run()
    assert result.test_score == 1
    declined = [
        event.payload["candidate_id"]
        for event in host.store.events_of_type("EvolutionRecorded")
        if not event.payload["accepted"]
    ]
    assert len(declined) == 1 and result.selected_candidate_id not in declined
    reflected = []
    for request in provider.requests:
        context = json.loads(request.spec.workspace_files["session_context.json"])
        if request.spec.kind == "reflect":
            reflected.extend(context["candidate_ids"])
        if request.spec.kind == "evolve":
            assert declined[0] not in context["candidate_ids"]
    assert declined[0] in reflected


def test_resume_after_candidate_event_does_not_repeat_editor(api, host):
    provider = ScriptedEvolution(api, host)
    interrupted = False

    def interrupt(event):
        nonlocal interrupted
        if event.event_type == "CandidateFinalized" and not interrupted:
            interrupted = True
            raise RuntimeError("injected crash")

    host.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="injected crash"):
        host.build_engine(provider).run()
    first = sum(r.spec.kind == "diagnose_patch" for r in provider.requests)
    assert first == 1
    resumed_host = api.EditingHost(
        host.settings, host.manifest, host.store.run_dir, TinyBackend(), TinyEvaluator()
    )
    resumed_provider = ScriptedEvolution(api, resumed_host)
    result = resumed_host.build_engine(resumed_provider).run()
    assert result.iterations == 14
    assert first + sum(r.spec.kind == "diagnose_patch" for r in resumed_provider.requests) == 7


def test_extended_epochs_keep_prior_events_and_delay_test_until_six(api, host, monkeypatch):
    from lrp_editing.evolution.staging import extend_run, install_milestones

    monkeypatch.setattr(
        "lrp_editing.evolution.staging.shutil.disk_usage",
        lambda _: SimpleNamespace(free=16 * 1024**3),
    )
    host.settings = replace(host.settings, batch_size=21)
    provider = ScriptedEvolution(api, host)

    def interrupt(event):
        if event.event_type == "IterationCompleted":
            raise RuntimeError("planned epoch boundary")

    host.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="planned epoch boundary"):
        host.build_engine(provider).run()
    prefix = host.store.events_path.read_bytes()
    assert not host.store.events_of_type("TestEvaluationStarted")
    settings = replace(
        host.settings,
        epochs=6,
        milestone_epochs=(4, 6),
        manifest_path=host.settings.manifest_path.with_name("extended.json"),
    )
    extended = extend_run(settings, host.manifest, host.store.run_dir)
    assert extended["status"] == "extended"
    assert host.store.events_path.read_bytes().startswith(prefix)
    assert extend_run(settings, host.manifest, host.store.run_dir)["status"] == "already_extended"
    resumed = api.EditingHost(
        settings, host.manifest, host.store.run_dir, TinyBackend(), TinyEvaluator()
    )
    engine = resumed.build_engine(ScriptedEvolution(api, resumed))
    install_milestones(resumed, engine)
    result = engine.run()
    assert result.iterations == 6
    assert len(resumed.store.events_of_type("IterationStarted")) == 6
    for epoch in (4, 6):
        milestone = json.loads(
            (resumed.store.run_dir / "milestones" / f"epoch_{epoch}.json").read_text()
        )
        assert milestone["epochs"] == epoch
        assert milestone["completed_iterations"] == epoch
        assert milestone["test_used"] is False
        assert milestone["development_score"] == 1
        assert milestone["checkpoint"]["candidate_id"] == result.selected_candidate_id
    test_start = resumed.store.events_of_type("TestEvaluationStarted")[0].sequence
    assert all(
        event.sequence < test_start
        for event in resumed.store.events_of_type("ExtensionStateChanged")
        if event.payload.get("namespace") == "lrp_editing.epoch_milestone"
    )


def test_extension_rejects_protocol_changes_and_completed_runs(api, host):
    from lrp_editing.evolution.staging import extend_run

    host.build_engine(ScriptedEvolution(api, host))
    changed = replace(host.settings, epochs=6, seed=43)
    with pytest.raises(ValueError, match="Only epochs"):
        extend_run(changed, host.manifest, host.store.run_dir)
    host.build_engine(ScriptedEvolution(api, host)).run()
    with pytest.raises(ValueError, match="before final selection"):
        extend_run(replace(host.settings, epochs=6), host.manifest, host.store.run_dir)


def test_extension_recovers_partial_metadata_transaction(api, host, monkeypatch):
    from lrp_editing.evolution.staging import extend_run

    host.settings = replace(host.settings, batch_size=21)

    def interrupt(event):
        if event.event_type == "IterationCompleted":
            raise RuntimeError("planned stop")

    host.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="planned stop"):
        host.build_engine(ScriptedEvolution(api, host)).run()
    prefix = host.store.events_path.read_bytes()
    settings = replace(host.settings, epochs=6, milestone_epochs=(4, 6))
    original = Path.replace

    def fail(source, target):
        if source.name == "splits.json.extend.tmp":
            raise OSError("injected metadata interruption")
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="injected metadata interruption"):
            extend_run(settings, host.manifest, host.store.run_dir)
    assert extend_run(settings, host.manifest, host.store.run_dir)["status"] == "extended"
    assert host.store.events_path.read_bytes().startswith(prefix)
    amendments = [
        event
        for event in host.store.events_of_type("ExtensionStateChanged")
        if event.payload.get("namespace") == "lrp_editing.epoch_budget"
    ]
    assert len(amendments) == 1


def test_extension_recovers_append_only_projection_gap(api, host, monkeypatch):
    from autosaddler.v2.core.serde import record

    from lrp_editing.evolution.staging import extend_run, validate_run_store

    host.build_engine(ScriptedEvolution(api, host))
    with monkeypatch.context() as patch:
        patch.setattr(host.store, "refresh_projections", lambda: None)
        host.store.append(
            "RunStarted",
            "tiny:run:start",
            {"seed_candidate": record(host.space.seed())},
        )
    prefix = host.store.events_path.read_bytes()
    settings = replace(host.settings, epochs=6, milestone_epochs=(4, 6))
    assert extend_run(settings, host.manifest, host.store.run_dir)["status"] == "extended"
    assert host.store.events_path.read_bytes().startswith(prefix)
    recovery = json.loads((host.store.run_dir / "amendments/projection_recovery.json").read_text())
    assert recovery["previous_event_count"] == 0
    assert recovery["recovered_event_count"] == 1
    assert recovery["events_modified"] is False
    host.store.validate_integrity()
    text = host.store.events_path.read_text()
    host.store.events_path.write_text(text.replace("tiny:run:start", "tiny:run:other", 1))
    with pytest.raises(ValueError, match="previous event prefix changed"):
        validate_run_store(host.store)


def test_missing_attribution_artifacts_produces_skip(api, host):
    host.settings = replace(host.settings, artifact_root=None)
    case = host.dataset.select([TRAIN_IDS[0]])[0]
    output = host.backend.generate([case])[0]
    attribution = host.attributions(
        host.seed_id, [{"case_id": case.case_id, "generation": output.__dict__}]
    )[0]
    assert attribution.status == "skipped"
    assert attribution.graph is None


def test_components_merge_without_arithmetic_and_reject_cycles_or_corruption(api, host):
    # Independent candidates change different tensors, so no addition/averaging is involved.
    model = torch.nn.Module()
    model.register_parameter("left", torch.nn.Parameter(torch.zeros(1, 2)))
    model.register_parameter("right", torch.nn.Parameter(torch.zeros(1, 2)))
    from lrp_editing.evolution.space import WeightSpace

    host.weights = WeightStore(model, "two-tensors", host.store.run_dir / "two", WeightConfig())
    host.space = WeightSpace(host.weights, host.backend, host.store.run_dir / "merge")
    seed = host.space.seed()
    host.weights.edit_weight("left", "set", 2, "left", [[0, 1], [0, 1]])
    left = child_from_current(api, host, seed, 0)
    host.space.checkout(seed.candidate_id)
    host.weights.edit_weight("right", "set", 3, "right", [[0, 1], [1, 2]])
    right = child_from_current(api, host, seed, 1)
    merged = host.space.compose(
        api.CompositionPlan(
            (left.candidate_id, right.candidate_id), {"right": right.candidate_id}, {}, "combine"
        )
    )
    host.space.checkout(merged.candidate_id)
    assert model.left.tolist() == [[2, 0]]
    assert model.right.tolist() == [[0, 3]]
    host.weights.reset()
    with pytest.raises(ValueError, match="another lineage"):
        child_from_current(api, host, merged, 3)
    with pytest.raises(ValueError, match="source"):
        host.space.validate_selection(
            {
                "parent_ids": [left.candidate_id, right.candidate_id],
                "component_sources": {"unknown": right.candidate_id},
            },
            [left.candidate_id, right.candidate_id],
        )
    blob = next(host.space.blob_root.glob("*.safetensors"))
    blob.chmod(0o644)
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        host.space.components(merged.candidate_id)


@pytest.mark.parametrize("fail_after_edit", [False, True])
def test_real_editor_adapter_uses_parent_baseline_and_denies_dev(
    api, host, fail_after_edit, monkeypatch
):
    from lrp_editing.tools import EditingTools

    monkeypatch.setattr("lrp_editing.evolution.provider.experiment_tools", lambda _: EditingTools)
    host.config = replace(host.config, editor=replace(host.config.editor, prompt_template="legacy"))
    host.build_engine(ScriptedEvolution(api, host))
    seed = host.space.seed()
    if fail_after_edit:
        parent = seed
        assert not host.weights.originals
    else:
        host.weights.edit_weight("weight", "set", 1, "parent edit", [[0, 1], [0, 1]])
        parent = child_from_current(api, host, seed, 0)
    host.space.checkout(parent.candidate_id)
    case_ids = list(TRAIN_IDS[:3])
    from lrp_editing.evaluation import record

    rows = [
        record(case, gen, host.evaluator.score(case, gen.response))
        for case, gen in zip(
            host.dataset.select(case_ids),
            host.backend.generate(host.dataset.select(case_ids)),
            strict=True,
        )
    ]
    evidence = host.store.write_json(
        "evidence/test.json",
        {"candidate_id": parent.candidate_id, "records": rows},
        kind="training-evidence",
    )
    spec = host.build_engine(ScriptedEvolution(api, host)).scenario.prompt_pack.session(
        "diagnose_patch",
        {
            "iteration": 1,
            "candidate_ids": [parent.candidate_id],
            "train_case_ids": case_ids,
            "evidence": {"uri": evidence.uri, "sha256": evidence.sha256, "kind": evidence.kind},
        },
    )
    actions = [
        ("get_case", {"case_id": "extra-0"}),
        (
            "edit_weight",
            {
                "name": "weight",
                "operation": "add",
                "values": 5,
                "selection": [[0, 1], [1, 2]],
                "reason": "temporary",
            },
        ),
        ("reset_weights", {}),
        ("read_weight", {"name": "weight", "original": True, "selection": [[0, 1], [0, 2]]}),
        (
            "edit_weight",
            {
                "name": "weight",
                "operation": "add",
                "values": 2,
                "selection": [[0, 1], [1, 2]],
                "reason": "child",
            },
        ),
    ]
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        index = len(seen) - 1
        if fail_after_edit and index == 2:
            raise RuntimeError("Injected transport failure after editing a new tensor")
        if index < len(actions):
            name, args = actions[index]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call-{index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        else:
            message = {"role": "assistant", "content": "Parent retained; second coordinate added."}
        return httpx.Response(
            200,
            json={
                "id": f"response-{index}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-6-astra",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if index < len(actions) else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = OpenAI(
        api_key="unit-test-not-a-secret",
        base_url="https://test.invalid",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    request = api.SessionRequest(
        "test",
        "test",
        spec,
        host.store.run_dir / "attempt",
        120,
        trace_dir=host.store.run_dir / "sessions/test",
    )
    result = asyncio.run(api.AstraProvider(host, client).run(request))
    client.close()
    assert bool((host.backend.model.weight == 0).all())
    if fail_after_edit:
        assert result.status == "failed"
        assert result.structured_output is None
        assert bool((host.weights.originals["weight"] == 0).all())
        return
    assert result.status == "completed", result.error
    assert "PRIVATE_DEV_TEST" not in json.dumps(seen)
    denied = json.loads(seen[1]["messages"][-1]["content"])
    assert not denied["ok"] and "accessible" in denied["error"]
    original = json.loads(seen[4]["messages"][-1]["content"])
    assert original["result"]["values"] == [[1, 0]]
    edited = host.space._blob(result.structured_output["updates"]["weight"])
    assert edited[0, :2].tolist() == [1, 2]
    assert len(result.usage) == 6 and len(result.tool_calls) == 5
    assert host.attributions(parent.candidate_id, rows)[0].status == "unavailable_for_parent"


@pytest.mark.parametrize("transport", ["chat_completions", "responses"])
@pytest.mark.parametrize("kind", ["evolve", "reflect"])
def test_structured_evolution_reflection_uses_real_sdk(api, host, transport, kind):
    host.config = replace(host.config, editor=replace(host.config.editor, api=transport))
    engine = host.build_engine(ScriptedEvolution(api, host))
    seed = host.space.seed()
    host.weights.edit_weight("weight", "set", 1, "parent edit", [[0, 1], [0, 1]])
    parent = child_from_current(api, host, seed, 0)
    context = {
        "iteration": 1,
        "candidate_ids": [seed.candidate_id, parent.candidate_id],
        "train_case_ids": list(TRAIN_IDS[:3]),
    }
    spec = engine.scenario.prompt_pack.session(kind, context)
    value = (
        {
            "schema_version": "autosaddler-evolution/v1",
            "parent_ids": [parent.candidate_id],
            "component_sources": {},
            "rationale": "Retain the accepted parent's edits.",
        }
        if kind == "evolve"
        else {
            "schema_version": "autosaddler-reflection/v1",
            "lessons": [
                {
                    "scope": "global",
                    "statement": "Synthetic lesson only.",
                    "evidence_case_ids": list(TRAIN_IDS[:3]),
                }
            ],
        }
    )
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        assert "PRIVATE_DEV_TEST" not in json.dumps(body)
        if transport == "chat_completions":
            payload = {
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-6-astra",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "id": "test",
                                    "function": {
                                        "name": "submit_result",
                                        "arguments": json.dumps(value),
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        else:
            payload = {
                "id": "test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-6-astra",
                "parallel_tool_calls": False,
                "tools": [],
                "output": [
                    {
                        "type": "function_call",
                        "id": "test",
                        "call_id": "test",
                        "name": "submit_result",
                        "arguments": json.dumps(value),
                        "status": "completed",
                    }
                ],
            }
        return httpx.Response(200, json=payload)

    client = OpenAI(
        api_key="unit-test-not-a-secret",
        base_url="https://test.invalid",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    request = api.SessionRequest("test", "test", spec, host.store.run_dir / "control", 120)
    result = asyncio.run(api.AstraProvider(host, client).run(request))
    client.close()
    assert result.status == "completed", result.error
    assert len(seen) == 1 and len(result.tool_calls) == 1
    assert result.structured_output["schema_version"] == value["schema_version"]
    assert bool((host.backend.model.weight == 0).all())


def test_structured_selection_can_correct_redundant_inherited_component(api, host, monkeypatch):
    from lrp_editing.agent import EditorResult

    host.settings = replace(host.settings, editor_transport="copilot")
    engine = host.build_engine(ScriptedEvolution(api, host))
    seed = host.space.seed()
    host.weights.edit_weight("weight", "set", 1, "parent edit", [[0, 1], [0, 1]])
    parent = child_from_current(api, host, seed, 0)
    spec = engine.scenario.prompt_pack.session(
        "evolve",
        {
            "iteration": 1,
            "candidate_ids": [seed.candidate_id, parent.candidate_id],
            "train_case_ids": list(TRAIN_IDS[:3]),
        },
    )

    async def correcting(config, content, tools, *args, **kwargs):
        assert config.max_tool_calls >= 2
        value = {
            "schema_version": "autosaddler-evolution/v1",
            "parent_ids": [parent.candidate_id],
            "component_sources": {"weight": parent.candidate_id},
            "rationale": "Retain the parent.",
        }
        rejected = tools.dispatch("submit_result", value)
        assert not rejected["ok"] and "Omit components inherited" in rejected["error"]
        assert not tools.submitted and tools.output is None
        accepted = tools.dispatch("submit_result", {**value, "component_sources": {}})
        assert accepted["ok"] and tools.submitted
        return EditorResult("completed", "Corrected selection", 2, 2, 0)

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", correcting)
    result = asyncio.run(
        api.AstraProvider(host).run(
            api.SessionRequest(
                "correction",
                "correction",
                spec,
                host.store.run_dir / "correction",
                120,
            )
        )
    )
    assert result.status == "completed", result.error
    assert result.structured_output["component_sources"] == {}


def test_online_prompt_revisits_upstream_localization_and_actual_epoch_budget(api, host):
    from lrp_editing.evolution.runtime import editing_system_prompt

    host.settings = replace(host.settings, epochs=6)
    engine = host.build_engine(ScriptedEvolution(api, host))
    host.settings = replace(host.settings, online_attribution={"enabled": True})
    spec = engine.scenario.prompt_pack.session(
        "reflect",
        {
            "iteration": 35,
            "candidate_ids": [host.seed_id],
            "train_case_ids": list(TRAIN_IDS[:3]),
        },
    )
    assert "Epoch 6 of 6" in spec.task_prompt
    assert "CURRENT parent" in spec.task_prompt
    prompt = editing_system_prompt(host.config, online=True)
    assert "inspect_attribution" in prompt
    assert "early, middle and late" in prompt
    assert "SESSION PARENT" in prompt
    assert "Historical LRP is supplied only" not in prompt


def test_candidate_publication_is_atomic(api, host, monkeypatch):
    from lrp_editing.evolution import space as module

    seed = host.space.seed()
    host.weights.edit_weight("weight", "set", 1, "atomic publication", [[0, 1], [0, 1]])
    original = module.write_json4

    def interrupt(path, value):
        if path.name == "lineage.json":
            raise OSError("injected partial write")
        original(path, value)

    monkeypatch.setattr(module, "write_json4", interrupt)
    with pytest.raises(OSError, match="partial write"):
        child_from_current(api, host, seed, 0)
    assert len(list(host.space.store_root.iterdir())) == 1
    monkeypatch.setattr(module, "write_json4", original)
    child = child_from_current(api, host, seed, 0)
    assert child.parent_ids == (seed.candidate_id,)


def test_checkpoint_publication_is_atomic(api, host, monkeypatch):
    from lrp_editing.evolution import space as module

    original = module.write_json4

    def interrupt(*args):
        raise OSError("injected partial checkpoint")

    monkeypatch.setattr(module, "write_json4", interrupt)
    with pytest.raises(OSError, match="partial checkpoint"):
        host.weights.checkpoint("selected")
    assert not list((host.weights.root / "checkpoints").iterdir())
    monkeypatch.setattr(module, "write_json4", original)
    saved = host.weights.checkpoint("selected")
    assert Path(saved["path"]).is_dir()


def test_evaluation_errors_are_not_zero_scores_and_cached_outputs_verified(api, host):
    engine = host.build_engine(ScriptedEvolution(api, host))

    class Sink:
        saved = None

        def completed(self, **kwargs):
            return self.saved

        def start(self, **kwargs):
            return "attempt", 1

        def complete(self, attempt_id, observation, cost):
            self.saved = observation

    sink = Sink()
    context = SimpleNamespace(
        split="development",
        repetitions=1,
        purpose="development",
        iteration=0,
        operation_id="error-evaluation",
        artifact_dir=host.store.run_dir / "evaluations/error",
        attempt_sink=sink,
    )
    calls = []

    def broken_generate(cases):
        calls.append(cases)
        raise RuntimeError("Injected generation failure")

    host.backend.generate = broken_generate
    evaluate = engine.scenario.evaluator.evaluate
    cases = engine.scenario.development_cases[:1]
    result = asyncio.run(evaluate(host.space.seed(), cases, context))
    observation = result.observations[0]
    assert observation.score is None and not observation.is_valid
    assert host.read_artifact(observation.output)["error_type"] == "RuntimeError"
    assert asyncio.run(evaluate(host.space.seed(), cases, context)) == result
    assert len(calls) == 1
    (host.store.run_dir / observation.output.uri).write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        asyncio.run(evaluate(host.space.seed(), cases, context))


def test_training_gate_blocks_regression_and_lost_coverage(api):
    from lrp_editing.evolution.runtime import NoRegressionImprovement

    def evaluation(scores):
        return SimpleNamespace(
            split="train",
            requested_case_ids=TRAIN_IDS[:3],
            observations=tuple(
                SimpleNamespace(
                    case_id=case_id, repetition=0, score=score, is_valid=score is not None
                )
                for case_id, score in zip(TRAIN_IDS[:3], scores, strict=True)
            ),
        )

    before = evaluation((1, 0, 0))
    after = evaluation((0, 1, 1))
    assert not NoRegressionImprovement().compare(before, after).accepted
    assert NoRegressionImprovement(no_regressions=False).compare(before, after).accepted
    invalid = evaluation((None, 1, 1))
    assert not NoRegressionImprovement(no_regressions=False).compare(before, invalid).accepted


def test_research_guard_covers_all_training_cases_and_reuses_saved_outputs(api, host):
    host.config = replace(host.config, editor=replace(host.config.editor, research_protocol=True))
    engine = host.build_engine(ScriptedEvolution(api, host))
    result = engine.run()
    assert result.iterations == 14
    references = list((host.store.run_dir / "training_guards").glob("*.ref.json"))
    assert len(references) >= 2
    for path in references:
        from autosaddler.v2.core.domain import ArtifactRef

        payload = host.read_artifact(ArtifactRef(**json.loads(path.read_text())))
        assert [row["case_id"] for row in payload["records"]] == list(TRAIN_IDS)
        assert all("PRIVATE_DEV_TEST" not in row["input"]["prompt"] for row in payload["records"])
    calls = len(host.backend.calls)
    _, guard, new_rollouts = host.training_guard(result.selected_candidate_id)
    assert new_rollouts == 0 and len(host.backend.calls) == calls
    assert all(row["score"]["strict_prompt"] for row in guard["records"])


def test_full_training_gate_rejects_regression_outside_current_batch(api):
    from lrp_editing.evolution.runtime import NoRegressionImprovement

    def row(case_id, checks):
        return {
            "case_id": case_id,
            "input": {"prompt": "say PASS"},
            "case_fingerprint": case_id,
            "generation": {"response": "PASS", "finish_reason": "eos"},
            "score": {"strict_prompt": all(checks), "strict_instructions": checks},
        }

    records = {
        "parent.json": {
            "candidate_id": "parent",
            "records": [
                row("target", [False]),
                row("outside-batch", [True, False]),
            ],
        },
        "child.json": {
            "candidate_id": "child",
            "records": [
                row("target", [True]),
                row("outside-batch", [False, False]),
            ],
        },
    }

    def evaluation(name, score):
        return SimpleNamespace(
            split="train",
            requested_case_ids=("target",),
            observations=(
                SimpleNamespace(
                    candidate_id=name,
                    case_id="target",
                    repetition=0,
                    score=score,
                    is_valid=True,
                    metadata={"training_guard": {"uri": f"{name}.json", "kind": "training-guard"}},
                ),
            ),
        )

    verdict = NoRegressionImprovement(guard_reader=lambda ref: records[ref.uri]).compare(
        evaluation("parent", 0),
        evaluation("child", 1),
    )
    assert not verdict.accepted
    assert "outside-batch" in verdict.reason and "instruction" in verdict.reason


def test_research_provider_captures_verified_fallback_not_interrupted_trial(api, host, monkeypatch):
    from dataclasses import asdict

    from lrp_editing.agent import EditorResult
    from lrp_editing.evaluation import record
    from lrp_editing.research import ResearchTools

    monkeypatch.setattr("lrp_editing.evolution.provider.experiment_tools", lambda _: ResearchTools)

    host.config = replace(
        host.config,
        editor=replace(
            host.config.editor,
            research_protocol=True,
            prompt_template="mit_exp8_evidence",
            numeric_python=sys.executable,
        ),
    )
    host.settings = replace(host.settings, editing=host.config, editor_transport="copilot")
    engine = host.build_engine(ScriptedEvolution(api, host))
    seed = host.space.seed()
    case_ids = list(TRAIN_IDS[:3])
    cases = host.dataset.select(case_ids)
    rows = [
        record(case, gen, host.evaluator.score(case, gen.response))
        for case, gen in zip(cases, host.backend.generate(cases), strict=True)
    ]
    evidence = host.store.write_json(
        "evidence/fallback.json",
        {"candidate_id": seed.candidate_id, "records": rows},
        kind="training-evidence",
    )
    spec = engine.scenario.prompt_pack.session(
        "diagnose_patch",
        {
            "iteration": 0,
            "candidate_ids": [seed.candidate_id],
            "train_case_ids": case_ids,
            "evidence": asdict(evidence),
        },
    )

    async def interrupted(config, content, tools, *args, **kwargs):
        assert tools.workspace is not None
        assert not tools.dispatch("get_case", {"case_id": "extra-0"})["ok"]
        tools.weights.edit_weight("weight", "set", 1, "verified", [[0, 1], [0, 3]])
        tools.evaluate_cases(case_ids, "edited")
        tools.weights.edit_weight("weight", "set", -1, "bad final trial", [[0, 1], [0, 3]])
        return EditorResult("max_rounds", "interrupted", 200, 3, 1)

    monkeypatch.setattr("lrp_editing.evolution.copilot_editor.run_copilot", interrupted)
    request = api.SessionRequest(
        "fallback",
        "fallback",
        spec,
        host.store.run_dir / "fallback-attempt",
        120,
        trace_dir=host.store.run_dir / "sessions/fallback",
    )
    result = asyncio.run(api.AstraProvider(host).run(request))
    assert result.status == "completed", result.error
    tensor = host.space._blob(result.structured_output["updates"]["weight"])
    assert tensor[0, :3].tolist() == [1, 1, 1]
    assert bool((host.backend.model.weight == 0).all())


def test_post_optimization_comparison_is_paired_and_resumable(api, host):
    from lrp_editing.evolution.comparison import compare_test

    provider = ScriptedEvolution(api, host)
    engine = host.build_engine(provider)
    with pytest.raises(ValueError, match="forbidden"):
        compare_test(host, None, engine.scenario.test_cases)
    result = engine.run()
    before_calls = len(host.backend.calls)
    report = compare_test(host, result, engine.scenario.test_cases)
    assert len(host.backend.calls) == before_calls + 2
    summary = json.loads(Path(report["summary"]).read_text())
    assert summary["before"]["strict_prompt_accuracy"] == 0
    assert summary["after"]["strict_prompt_accuracy"] == 1
    assert summary["deltas"]["strict_prompt_accuracy"]["percentage_points"] == 100
    assert summary["deltas"]["strict_prompt_accuracy"]["relative_percent"] is None
    assert not summary["test_used_for_optimization"]
    before_calls = len(host.backend.calls)
    assert compare_test(host, result, engine.scenario.test_cases) == report
    assert len(host.backend.calls) == before_calls
    assert len(host.store.events_of_type("TestEvaluationCompleted")) == 1


def test_test_comparison_reports_regressions_and_invalid_coverage(api):
    from lrp_editing.evolution.comparison import summarize

    def row(case_id, passed):
        return {
            "case_id": case_id,
            "case_fingerprint": case_id,
            "score": {
                "strict_prompt": passed,
                "loose_prompt": passed,
                "strict_instructions": [passed],
                "loose_instructions": [passed],
            },
            "generation": {"response": str(passed), "finish_reason": "eos"},
        }

    before = [row("a", True), row("b", False), row("c", False)]
    after = [row("a", False), row("b", True), row("c", True)]
    summary = summarize(before, after)
    assert summary["paired"]["fixed_case_ids"] == ["b", "c"]
    assert summary["paired"]["regressed_case_ids"] == ["a"]
    assert summary["deltas"]["strict_prompt_accuracy"]["percentage_points"] == pytest.approx(
        100 / 3
    )
    assert summary["deltas"]["strict_prompt_accuracy"]["relative_percent"] == pytest.approx(100)
    after[0] = {"case_id": "a", "error": "failed"}
    incomplete = summarize(before, after)
    assert not incomplete["complete"]
    assert incomplete["deltas"]["strict_prompt_accuracy"]["percentage_points"] is None


def test_test_split_locked_and_nontrain_evidence_rejected(api, host):
    from lrp_editing.evolution.runtime import EditingEvaluator, TrainingEvidence

    engine = host.build_engine(ScriptedEvolution(api, host))
    context = SimpleNamespace(split="test")
    with pytest.raises(ValueError, match="locked"):
        asyncio.run(
            EditingEvaluator(host).evaluate(host.space.seed(), engine.scenario.test_cases, context)
        )
    with pytest.raises(ValueError, match="training"):
        TrainingEvidence(host).build(SimpleNamespace(split="development"))
