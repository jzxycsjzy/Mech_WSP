"""Explicit real-model validation of shared generation/edit/AttnLRP state."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path('/data/rongyuan/lrp_model_editing')
RUN = ROOT / 'runs/qwen17_shared_tf_lrp_20261209'
OLD = ROOT / 'runs/qwen17_vllm_devaccept_20261208'
OUT = RUN / 'preflight/shared_gpu_final'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def setup():
    assert Path.cwd().resolve() == ROOT
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from lrp_editing.config import load_config
    from lrp_editing.data import Dataset
    cfg = load_config(OLD / 'editing.json')
    model_options = dict(vllm_work_dir=str(RUN / 'temp/vllm_validation'))
    if hasattr(cfg.model, 'shared_lrp'):
        model_options['shared_lrp'] = False
    cfg = replace(cfg, model=replace(cfg.model, **model_options),
        generation=replace(cfg.generation, max_new_tokens=64))
    cases = Dataset.load(cfg.data.path).select(cfg.data.edit_case_ids[:3])
    return cfg, cases


def model_logits(backend, ids):
    with torch.no_grad():
        return backend.model(input_ids=torch.tensor([ids], device='cuda:0'),
                             use_cache=False).logits[0, -1].float().cpu().numpy()


def assert_clean(model):
    assert all(not m._forward_hooks for m in model.modules()), 'Forward hook leaked'
    assert all(not m._backward_hooks for m in model.modules()), 'Backward hook leaked'
    assert all(p.grad is None for p in model.parameters()), 'Parameter gradient leaked'
    for layer in model.model.layers:
        assert not hasattr(layer, 'output'), 'Layer activation leaked'
        assert not hasattr(layer.post_attention_layernorm, 'mid_activation'), 'Mid activation leaked'


def reference():
    cfg, cases = setup()
    from lrp_editing.backends import TransformersBackend
    backend = TransformersBackend(cfg.model, cfg.generation)
    generations = backend.generate(cases)
    prompt_ids = backend._encode(cases[0]).input_ids[0].tolist()
    prefix = prompt_ids[:min(48, len(prompt_ids))]
    target = backend.tokenizer.encode(',', add_special_tokens=False)[0]
    contrast = backend.tokenizer.encode('.', add_special_tokens=False)[0]
    np.save(OUT / 'unpatched_logits.npy', model_logits(backend, prefix))
    seed = 'sha256:c851f09a380449b286fdd9c13e5490dd8920095c489fbace218db6400fcdba2e'
    request = dict(model=str(ROOT / 'models/Qwen3-1.7B'),
        prompt=backend.tokenizer.decode(prefix, clean_up_tokenization_spaces=False),
        error_prefix='', exact_input_ids=prefix,
        target_token=backend.tokenizer.decode([target]), target_token_id=target,
        contrast_token_id=contrast, device='cuda:0', dtype='float32',
        granularity='block', chunk_size=16, max_tokens=4096,
        transition_layers=[12,13,14], graph_format='dense_npz', threads=4,
        parent_manifest=str(OLD / 'results/epoch1/candidates' / seed[7:] / 'candidate.json'),
        blob_root=str(OLD / 'results/epoch1/tensor_blobs'), candidate_id=seed)
    write(OUT / 'request.json', request)
    write(OUT / 'unpatched_reference.json', dict(
        case_ids=[c.case_id for c in cases], token_ids=[list(g.token_ids) for g in generations],
        prefix=prefix, target=target, contrast=contrast, complete=True))
    print('unpatched reference complete', flush=True)


def compare_graphs(left_dir, right_dir):
    left = json.loads((left_dir / 'attribution_graph.json').read_text())
    right = json.loads((right_dir / 'attribution_graph.json').read_text())
    errors = {}
    def compare(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
        errors[name] = float(np.max(np.abs(a-b)))
    compare('score', left['metadata']['score'], right['metadata']['score'])
    compare('nodes', [n['relevance'] for n in left['nodes']],
            [n['relevance'] for n in right['nodes']])
    for a in left['transitions']:
        b = next(b for b in right['transitions'] if b['target']==a['target'])
        with np.load(left_dir / a['file']) as av, np.load(right_dir / b['file']) as bv:
            compare(a['target'], av['matrix'], bv['matrix'])
    return errors


def shared():
    cfg, cases = setup()
    from lrp_editing.backends import build_backend
    from lrp_editing.weights import WeightStore
    from lrp_editing.config import WeightConfig
    cfg = replace(cfg, model=replace(cfg.model, shared_lrp=True))
    started = time.monotonic()
    backend = build_backend(cfg.model, cfg.generation)
    resident = backend.resident_attributor
    from external.debug_xai import adapter
    from lrp_editing.evolution.online import OnlineAttribution
    from lrp_editing.io import file_hash
    tested_sources = {p.relative_to(RUN).as_posix():file_hash(p)
        for p in (RUN/'code').rglob('*.py') if '__pycache__' not in p.parts}
    values = json.loads((OUT / 'request.json').read_text())
    for name in ('model','parent_manifest','blob_root'):
        values[name] = Path(values[name])
    request = adapter.Request(**values)
    pointers = {n:p.data_ptr() for n,p in backend.model.named_parameters()}
    original_model = id(backend.model)
    original_sync = backend._client.sync_weights
    syncs=[]
    def recorded_sync(tensors):
        result=original_sync(tensors)
        syncs.append(dict(names=sorted(tensors), receipt=result))
        return result
    backend._client.sync_weights = recorded_sync
    records={}
    def forbid_reload(*args, **kwargs):
        raise AssertionError('Resident request attempted full model reload')
    loader = adapter.modeling_qwen3.Qwen3ForCausalLM.from_pretrained
    adapter.modeling_qwen3.Qwen3ForCausalLM.from_pretrained = forbid_reload
    try:
        reference=json.loads((OUT / 'unpatched_reference.json').read_text())
        patched=model_logits(backend,reference['prefix'])
        normal=np.load(OUT / 'unpatched_logits.npy')
        np.testing.assert_allclose(normal,patched,rtol=1e-4,atol=1e-3)
        records['forward_max_abs_error']=float(np.max(np.abs(normal-patched)))
        with backend.transformers_session():
            initial=backend.generate(cases)
            records['patched_generation_exact']= [list(g.token_ids) for g in initial]==reference['token_ids']
            for label in ('resident_first','resident_repeat'):
                t=time.monotonic()
                resident.attribute(request,output_dir=OUT/label)
                records[label+'_seconds']=time.monotonic()-t
                assert_clean(backend.model)
            records['isolated_equivalence']=compare_graphs(OUT/'isolated',OUT/'resident_first')
            records['repeat_equivalence']=compare_graphs(OUT/'resident_first',OUT/'resident_repeat')
            original_snapshot=adapter.snapshot_nodes
            def fail_snapshot(*args, **kwargs):
                raise RuntimeError('intentional attribution cleanup validation')
            adapter.snapshot_nodes=fail_snapshot
            try:
                try:
                    resident.attribute(request,output_dir=OUT/'injected_failure')
                except RuntimeError as error:
                    assert 'intentional attribution cleanup' in str(error)
                else:
                    raise AssertionError('Injected failure not reached')
            finally:
                adapter.snapshot_nodes=original_snapshot
            assert_clean(backend.model)
            after=backend.generate(cases)
            assert [g.token_ids for g in after]==[g.token_ids for g in initial]
            records['generation_after_lrp_and_failure_exact']=True
            weights=WeightStore(backend.model,backend.identity,OUT/'editing',
                                WeightConfig(edit_policy='mit_exp8',allowed_layers=(12,13,14)))
            name='model.layers.13.mlp.down_proj.weight'
            before=dict(backend.model.named_parameters())[name].detach().cpu().clone()
            weights.edit_weight(name,'add',0.125,'shared model validation',[[0,1],[0,1]])
            backend.reload_weights(weights.revision)
            backend.generate(cases[:1])
            assert not syncs, 'Inner edit/generation synchronized vLLM'
            # Reconstruct an older immutable objective while preserving caller's edit.
            resident.attribute(request,output_dir=OUT/'old_candidate_replay')
            parameter=dict(backend.model.named_parameters())[name]
            assert parameter[0,0].item()==(before[0,0]+0.125).item()
            assert_clean(backend.model)
            weights.reset()
            backend.reload_weights(weights.revision)
            assert torch.equal(parameter.detach().cpu(),before)
            rolled=backend.generate(cases)
            assert [g.token_ids for g in rolled]==[g.token_ids for g in initial]
            records['edit_and_rollback_exact']=True
            online=object.__new__(OnlineAttribution)
            online.root=OUT
            online.host=type('Host',(),{'backend':backend})()
            online.config=dict(device='cuda:0',max_tokens=4096,chunk_size=16,timeout_seconds=900,
                               all_cases=True,prebuild_transition_layers=[12,13,14])
            online.event=lambda *args,**kwargs:None
            path=OUT/'resident_first/attribution_graph.json'
            frozen=file_hash(path)
            lazy_path,transition=online.ensure_transition(path,'L27.post')
            assert transition['target']=='L27.post'
            assert file_hash(path)==frozen
            second_path,_=online.ensure_transition(path,'L27.post')
            assert second_path==lazy_path
            records['lazy_outer_and_cache_verified']=True
            assert_clean(backend.model)
            assert not syncs, 'Inner LRP/lazy operations synchronized vLLM'
        # Official engine sync and rollback occur only at the outer boundary.
        base_v=backend.generate(cases)
        count=len(syncs)
        with backend.transformers_session():
            weights.edit_weight(name,'add',0.125,'outer synchronization validation',[[0,1],[0,1]])
            backend.reload_weights(weights.revision)
        assert len(syncs)==count
        backend.generate(cases[:1])
        assert len(syncs)==count+1
        with backend.transformers_session():
            weights.reset()
            backend.reload_weights(weights.revision)
        restored_v=backend.generate(cases)
        assert [g.token_ids for g in restored_v]==[g.token_ids for g in base_v]
        assert len(syncs)==count+2
        assert id(backend.model)==original_model
        assert pointers=={n:p.data_ptr() for n,p in backend.model.named_parameters()}
        assert_clean(backend.model)
        records.update(complete=True,shared_single_model=True,no_resident_model_reload=True,
            vllm_boundary_sync_verified=True,experiment_weights_changed=False,
            synchronization=syncs,case_ids=[c.case_id for c in cases],
            validation_generation_max_new_tokens=cfg.generation.max_new_tokens,
            elapsed_seconds=time.monotonic()-started)
        records['evidence_sha256']={str(p):file_hash(p) for p in OUT.rglob('*') if p.is_file()}
        final_sources={p.relative_to(RUN).as_posix():file_hash(p)
            for p in (RUN/'code').rglob('*.py') if '__pycache__' not in p.parts}
        assert tested_sources == final_sources, 'Source changed during GPU validation'
        records['source_sha256']=tested_sources
        write(RUN/'preflight/shared_validation.json',records)
        print(json.dumps(records,ensure_ascii=False),flush=True)
    finally:
        adapter.modeling_qwen3.Qwen3ForCausalLM.from_pretrained=loader
        backend.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('reference','isolated','shared'))
    args=p.parse_args()
    if args.stage=='reference': reference()
    elif args.stage=='shared': shared()
    else:
        assert Path.cwd().resolve()==ROOT
        started=time.monotonic()
        subprocess.run([sys.executable,'-P','-u','-B','-m','external.debug_xai.online_worker',
            '--request',str(OUT/'request.json'),'--output',str(OUT/'isolated')],
            cwd=ROOT,env=os.environ.copy(),check=True,timeout=900)
        write(OUT/'isolated_timing.json',{'seconds':time.monotonic()-started})


if __name__=='__main__': main()
