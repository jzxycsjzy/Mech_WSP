"""Inner search must neither synchronize vLLM nor compare mixed-backend baselines."""

# ruff: noqa: F811 -- pytest injects imported fixture functions by parameter name.

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_backends_attribution import tiny_qwen  # noqa: F401
from test_evolution import TRAIN_IDS, ScriptedEvolution, api  # noqa: F401
from test_evolution import host as evolution_host  # noqa: F401
from test_hybrid_backend import FakeClient, hybrid

from lrp_editing.config import Config, ModelConfig
from lrp_editing.evaluation import Generation, Score, record


def test_transformers_session_uses_live_edits_without_vllm_sync_and_restores_route(
    tiny_qwen, tmp_path, dataset
):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    backend.generate(dataset.cases[:1])
    before_versions = dict(backend._versions)
    with pytest.raises(RuntimeError, match="interrupt inner search"):
        with backend.transformers_session():
            with torch.no_grad():
                backend.model.lm_head.weight.add_(0.25)
            final_tensor = backend.model.lm_head.weight.detach().clone()
            backend.reload_weights(5)
            rows = backend.generate(dataset.cases[:2])
            assert len(rows) == 2
            assert backend.generate_prefixes([[4, 5]], max_new_tokens=2)
            assert len(client.batches) == 1
            assert client.updates == []
            assert backend._versions == before_versions
            raise RuntimeError("interrupt inner search")
    backend.generate(dataset.cases[:1])
    assert len(client.batches) == 2
    assert len(client.updates) == 1
    assert torch.equal(client.updates[0]["lm_head.weight"], final_tensor)
    backend.close()


def test_nested_transformers_session_does_not_restore_outer_route_early(
    tiny_qwen, tmp_path, dataset
):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    with backend.transformers_session():
        with backend.transformers_session():
            backend.generate(dataset.cases[:1])
        backend.generate(dataset.cases[:1])
        assert client.batches == []
    backend.generate(dataset.cases[:1])
    assert len(client.batches) == 1
    backend.close()


class RouteBackend:
    def __init__(self, tf_passes):
        self.route = "vllm"
        self.tf_passes = tf_passes
        self.requests = []

    @contextmanager
    def transformers_session(self):
        previous = self.route
        self.route = "transformers"
        try:
            yield self
        finally:
            self.route = previous

    def generate(self, cases):
        self.requests.append((self.route, tuple(c.case_id for c in cases)))
        return [
            Generation(
                c.case_id,
                "PASS" if self.tf_passes[i] else "FAIL",
                "PASS" if self.tf_passes[i] else "FAIL",
                1,
                "eos",
                "",
                (2,),
            )
            for i, c in enumerate(cases)
        ]


def route_host(dataset, tf_passes):
    evaluator = SimpleNamespace(
        score=lambda case, response: Score((response == "PASS",), (response == "PASS",))
    )
    backend = RouteBackend(tf_passes)
    host = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(shared_lrp=True)),
        backend=backend,
        dataset=dataset,
        evaluator=evaluator,
    )
    official = [
        record(
            case,
            Generation(case.case_id, "VFAIL", "VFAIL", 1, "eos", "", (2,)),
            Score((False,), (False,)),
        )
        for case in dataset.cases[:2]
    ]
    return host, official


def test_inner_baseline_is_generated_in_tf_and_context_remains_active_for_editor(dataset):
    from lrp_editing.evolution.generation_routing import editing_baseline

    host, official = route_host(dataset, [False, True])
    with editing_baseline(host, official, host.backend) as baseline:
        assert baseline["route"] == "transformers"
        assert host.backend.route == "transformers"
        assert [r["score"]["strict_prompt"] for r in baseline["records"]] == [False, True]
        assert baseline["official_records"] == official
    assert host.backend.route == "vllm"
    assert host.backend.requests == [("transformers", ("smoke-1", "passing"))]


def test_tf_all_passed_falls_back_to_vllm_with_original_official_baseline(dataset):
    from lrp_editing.evolution.generation_routing import editing_baseline

    host, official = route_host(dataset, [True, True])
    with editing_baseline(host, official, host.backend) as baseline:
        assert baseline["route"] == "vllm"
        assert baseline["fallback_reason"]
        assert baseline["records"] == official
        assert host.backend.route == "vllm"
        assert all(r["score"]["strict_prompt"] for r in baseline["transformers_records"])


def test_shared_lrp_config_is_opt_in_and_roundtrips():
    assert ModelConfig().shared_lrp is False
    assert Config(model=ModelConfig(shared_lrp=True)).to_dict()["model"]["shared_lrp"] is True


def test_shared_outer_restore_defers_sync_until_official_generation(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    backend._config = replace(backend._config, shared_lrp=True)
    with torch.no_grad():
        backend.model.lm_head.weight.add_(0.25)
    backend.reload_weights(5)
    assert client.updates == []
    backend.generate(dataset.cases[:1])
    assert len(client.updates) == 1
    backend.close()


def test_generation_provenance_distinguishes_actual_route(tiny_qwen, tmp_path, dataset):
    client = FakeClient()
    backend = hybrid(tiny_qwen, tmp_path, client)
    # Routing metadata is required even in the directly exercised routing context.
    with backend.transformers_session():
        tf_record = record(
            dataset.cases[0], backend.generate(dataset.cases[:1])[0], Score((False,), (False,))
        )
    v_record = record(
        dataset.cases[0], backend.generate(dataset.cases[:1])[0], Score((True,), (True,))
    )
    assert tf_record["generation"]["provenance"]["backend"] == "transformers"
    assert v_record["generation"]["provenance"]["backend"] == "vllm"
    assert tf_record["generation"]["provenance"]["protocol"]
    backend.close()


def test_official_mixed_batch_defers_lrp_until_search_baseline_exists(tmp_path):
    from test_continuation_protocol import measurement_host

    from lrp_editing.evolution.lrp_measurements import attribute_training_batch

    host, observations, context, calls, receipts = measurement_host(tmp_path, [False, True])
    host.config = SimpleNamespace(model=SimpleNamespace(shared_lrp=True))
    attribute_training_batch(host, "parent", observations, context)
    assert calls == []
    assert receipts[0]["status"] == "deferred_to_editing_baseline"
    assert not any("graph_file" in row for row in receipts[0]["cases"])


def test_shared_all_passed_official_batch_still_skips_lrp(tmp_path):
    from test_continuation_protocol import measurement_host

    from lrp_editing.evolution.lrp_measurements import attribute_training_batch

    host, observations, context, calls, receipts = measurement_host(tmp_path, [True, True])
    host.config = SimpleNamespace(model=SimpleNamespace(shared_lrp=True))
    attribute_training_batch(host, "parent", observations, context)
    assert calls == []
    assert receipts[0]["status"] == "skipped_all_passed"


def test_search_attribution_receipt_keeps_official_and_tf_evidence_separate(tmp_path):
    from test_continuation_protocol import measurement_host

    from lrp_editing.evolution.lrp_measurements import record_editing_attribution

    host, observations, context, calls, receipts = measurement_host(tmp_path, [False, True])
    official = [host.read_artifact(o.output) for o in observations]
    search = [
        {**row, "generation": {"token_ids": [20, i]}, "score": {"strict_prompt": False}}
        for i, row in enumerate(official)
    ]
    artifacts = host.attributions("parent", search)
    reference = {"uri": "search-baselines/a.json", "sha256": "sha256:example"}
    record_editing_attribution(
        host,
        "parent",
        search,
        artifacts,
        iteration=0,
        operation_id=context.operation_id,
        official_rows=official,
        search_backend="transformers",
        baseline_ref=reference,
    )
    receipt = receipts[-1]
    assert receipt["status"] == "measured"
    assert receipt["search_baseline"] == reference
    assert (
        receipt["cases"][0]["generated_token_ids_sha256"]
        != receipt["official_cases"][0]["generated_token_ids_sha256"]
    )
    assert receipt["cases"][1]["strict_prompt"] is False
    assert receipt["official_cases"][1]["strict_prompt"] is True


def test_resident_graph_deadline_restores_existing_process_alarm():
    import signal
    import time

    from lrp_editing.evolution.resident_deadline import resident_graph_deadline

    if not hasattr(signal, "setitimer"):
        pytest.skip("POSIX timer test")
    original_handler = signal.getsignal(signal.SIGALRM)
    original_timer = signal.getitimer(signal.ITIMER_REAL)

    def parent_handler(*_):
        pass

    try:
        signal.signal(signal.SIGALRM, parent_handler)
        signal.setitimer(signal.ITIMER_REAL, 2)
        with pytest.raises(TimeoutError, match="Resident attribution"):
            with resident_graph_deadline(0.02):
                time.sleep(0.1)
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 1.5 < remaining < 2
        assert interval == 0
        assert signal.getsignal(signal.SIGALRM) is parent_handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original_handler)
        signal.setitimer(signal.ITIMER_REAL, *original_timer)


def test_online_resident_graph_uses_same_model_path_and_never_spawns_worker(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from threading import RLock

    from lrp_editing.evolution import online as module

    requests = []
    graph = {
        "metadata": {
            "exact_input_ids": [1],
            "target": {"id": 2},
            "contrast": None,
            "score": 1.5,
            "stages": [{"id": "embedding"}, {"id": "L0.post"}],
            "num_tokens": 1,
            "transition_coverage": {
                "schema": "debug-xai.transition-coverage.v1",
                "mode": "full",
                "full_model_forward_backward": True,
                "all_stage_nodes": True,
                "requested_layers": None,
                "computed_transitions": [{"source": "embedding", "target": "L0.post"}],
                "total_transitions": 1,
                "expected_stored_edges": 1,
            },
        }
    }

    class Resident:
        lock = RLock()

        def attribute(self, request, *, output_dir):
            requests.append(request)
            assert isinstance(request.model, Path)
            assert isinstance(request.parent_manifest, Path)
            assert isinstance(request.blob_root, Path)
            output_dir.mkdir()
            (output_dir / "attribution_graph.json").write_text(json.dumps(graph))

    resident = Resident()
    online = object.__new__(module.OnlineAttribution)
    online.host = SimpleNamespace(
        backend=SimpleNamespace(resident_attributor=resident, _lock=resident.lock)
    )
    online.config = {"timeout_seconds": 5}
    online.event = lambda *args, **kwargs: None
    online.verify_graph = lambda directory, candidate: json.loads(
        (directory / "attribution_graph.json").read_text()
    )
    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: pytest.fail("Resident graph spawned a worker")
    )
    request = dict(
        model=str(tmp_path),
        parent_manifest=str(tmp_path / "candidate.json"),
        blob_root=str(tmp_path),
        prompt="x",
        target_token="x",
        candidate_id="parent",
        exact_input_ids=[1],
        target_token_id=2,
        contrast_token_id=None,
    )
    directory, result = online.run_graph(tmp_path, request, 1.5)
    assert len(requests) == 1
    assert result["metadata"]["score"] == 1.5
    assert directory.name == "graph_attempt_001"


@pytest.mark.parametrize(
    "tf_passes, expected_route", [([False, True], "transformers"), ([True, True], "vllm")]
)
@pytest.mark.parametrize("editor_fails", [False, True])
def test_provider_keeps_search_route_through_editor_and_seals_separate_evidence(
    api, evolution_host, monkeypatch, tf_passes, expected_route, editor_fails
):
    import asyncio
    import json
    from dataclasses import asdict

    from lrp_editing.attribution import Attribution
    from lrp_editing.evolution import provider as module
    from lrp_editing.io import file_hash
    from lrp_editing.tools import EditingTools

    host = evolution_host
    host.config = replace(
        host.config,
        model=replace(host.config.model, shared_lrp=True),
        editor=replace(host.config.editor, prompt_template="legacy"),
    )
    engine = host.build_engine(ScriptedEvolution(api, host))
    parent = host.space.seed()
    cases = host.dataset.select(TRAIN_IDS[:2])
    official = [
        record(
            case,
            Generation(case.case_id, "VFAIL", "VFAIL", 1, "eos", "", (9,)),
            Score((False,), (False,)),
        )
        for case in cases
    ]
    evidence = host.store.write_json(
        "evidence/shared.json",
        {"candidate_id": parent.candidate_id, "records": official},
        kind="training-evidence",
    )
    routing = RouteBackend(tf_passes)
    host.backend.transformers_session = routing.transformers_session
    host.backend.generate = routing.generate
    seen = []

    def attributions(candidate_id, rows):
        seen.append((routing.route, rows))
        path = host.store.run_dir / "provided_graph.json"
        path.write_text("{}")
        return [
            Attribution(
                row["case_id"], "provided", graph_file=str(path), graph_sha256=file_hash(path)
            )
            for row in rows
        ]

    host.attributions = attributions
    monkeypatch.setattr(module, "experiment_tools", lambda _: EditingTools)

    class Editor:
        client = None

        def __init__(self, *args):
            pass

        def run(self, content, tools, trace, **kwargs):
            assert routing.route == expected_route
            assert [row["generation"]["raw_response"] for row in tools.baseline.values()] == (
                ["FAIL", "PASS"] if expected_route == "transformers" else ["VFAIL", "VFAIL"]
            )
            tools.evaluate_cases([case.case_id for case in cases], "edited")
            if editor_fails:
                raise RuntimeError("Injected editor failure")
            return SimpleNamespace(status="completed", summary="parent retained")

    monkeypatch.setattr(module, "OpenAIEditor", Editor)
    spec = engine.scenario.prompt_pack.session(
        "diagnose_patch",
        {
            "iteration": 0,
            "candidate_ids": [parent.candidate_id],
            "train_case_ids": [case.case_id for case in cases],
            "evidence": asdict(evidence),
        },
    )
    request = api.SessionRequest(
        "shared-session", "shared-operation", spec, host.store.run_dir / "shared-session", 120
    )
    result = asyncio.run(module.AstraProvider(host).run(request))
    assert result.status == ("failed" if editor_fails else "completed"), result.error
    assert seen[0][0] == expected_route
    assert routing.route == "vllm"
    assert [route for route, _ in routing.requests] == ["transformers", expected_route]
    baselines = list((host.store.run_dir / "search_baselines").glob("*.json"))
    assert len(baselines) == 1
    baseline = json.loads(baselines[0].read_text())
    assert baseline["route"] == expected_route
    assert baseline["official_records"] == json.loads(json.dumps(official))
    receipts = list((host.store.run_dir / "lrp_measurements").glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["protocol"] == "shared-tf-lrp/v1"
    assert receipt["search_backend"] == expected_route
    assert host.read_artifact(type(evidence)(**receipt["search_baseline"])) == baseline


@pytest.mark.parametrize("failure_stage", ["generation", "attribution"])
def test_shared_preparation_failure_aborts_iteration_and_restores_route(
    api, evolution_host, monkeypatch, failure_stage
):
    import asyncio
    from dataclasses import asdict

    from autosaddler.v2.core.domain import FatalSessionError

    from lrp_editing.evolution import provider as module

    host = evolution_host
    host.config = replace(host.config, model=replace(host.config.model, shared_lrp=True))
    engine = host.build_engine(ScriptedEvolution(api, host))
    parent = host.space.seed()
    cases = host.dataset.select(TRAIN_IDS[:2])
    rows = [
        record(
            case,
            Generation(case.case_id, "FAIL", "FAIL", 1, "eos", "", (9,)),
            Score((False,), (False,)),
        )
        for case in cases
    ]
    evidence = host.store.write_json(
        "evidence/failure.json",
        {"candidate_id": parent.candidate_id, "records": rows},
        kind="training-evidence",
    )
    routing = RouteBackend([False, True])
    host.backend.transformers_session = routing.transformers_session
    host.backend.generate = routing.generate

    def fail(*args):
        assert routing.route == "transformers"
        raise RuntimeError("Injected preparation failure")

    if failure_stage == "generation":
        host.backend.generate = fail
    else:
        host.attributions = fail
    monkeypatch.setattr(
        module, "OpenAIEditor", lambda *args: pytest.fail("Editor reached before attribution")
    )
    spec = engine.scenario.prompt_pack.session(
        "diagnose_patch",
        {
            "iteration": 0,
            "candidate_ids": [parent.candidate_id],
            "train_case_ids": [case.case_id for case in cases],
            "evidence": asdict(evidence),
        },
    )
    request = api.SessionRequest(
        "failure-session", "failure-operation", spec, host.store.run_dir / "failure-session", 120
    )
    with pytest.raises(FatalSessionError, match="Injected preparation failure"):
        asyncio.run(module.AstraProvider(host).run(request))
    assert routing.route == "vllm"
    assert host.space.capture() == host.space.components(host.seed_id)
    assert not list((host.store.run_dir / "lrp_measurements").glob("*.json"))
