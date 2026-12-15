"""379-case history-only replay with a fixed held-out TEST and detached execution."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import detached as d
from configure import build_configs,validate_protocol,INITIAL,SEED

HERE=Path(__file__).resolve().parent
CODE=HERE/'verified_implementation/code'
RESULTS=HERE/'results/epoch1'

def freeze(path,value):
    if path.exists():
        if d.load(path)!=value:raise RuntimeError('Frozen artifact differs: '+str(path))
    else:d.atomic(path,value)

def runtime():
    d.assert_context()
    import lrp_editing
    if not Path(lrp_editing.__file__).resolve().is_relative_to(CODE/'src'):
        raise RuntimeError('Require the verified source snapshot')
    from lrp_editing.evolution.settings import load_settings
    from lrp_editing.evolution.upstream import activate
    settings=load_settings(HERE/'evolution.json');activate(settings.autosaddler_root)
    if (settings.iterations!=374 or not settings.history_only_acceptance
        or settings.require_development_improvement or not settings.protect_skipped_cases
        or settings.training_protection_max_failures!=1):raise RuntimeError('Unexpected history-only settings')
    return settings

def verify_inputs():
    source=HERE/'provenance/source_run'
    expected=build_configs(*(d.load(source/n) for n in ('editing.json','evolution.json','data_protocol.json')))
    actual=tuple(d.load(HERE/n) for n in ('editing.json','evolution.json','data_protocol.json'))
    if actual!=expected:raise RuntimeError('Frozen configs changed')
    validate_protocol(*actual);d.verify_files(HERE,actual[2]['file_sha256'])
    release=HERE/'verified_implementation';evidence=d.load(release/'status.json')
    if (evidence.get('status')!='passed' or evidence.get('exit_code')!=0
        or evidence.get('code_unchanged') is not True or d.sha(release/'pytest.log')!=evidence.get('log_sha256')):
        raise RuntimeError('Verified implementation test evidence failed')
    d.verify_files(release,d.load(release/'manifest.json')['file_sha256'])
    d.verify_files(HERE,evidence['wrapper_file_sha256'])
    return actual[2]

def prepare():
    settings=runtime();data=verify_inputs()
    from lrp_editing.evolution.settings import prepared_manifest
    from bootstrap_seed import audit_source
    _,prefix,_=audit_source()
    architecture=d.load(Path(settings.editing.model.name_or_path)/'config.json')
    if architecture.get('num_hidden_layers')!=28 or architecture.get('hidden_size')!=2048:
        raise RuntimeError('Unexpected original model architecture')
    manifest=prepared_manifest(settings);freeze(HERE/'manifest.json',manifest)
    freeze(HERE/'prefix_import.json',prefix)
    freeze(HERE/'model_provenance.json',dict(model=settings.editing.model.name_or_path,
        num_hidden_layers=28,hidden_size=2048,allowed_layers=[12,13,14],initial_candidate_id=SEED))
    return dict(prepared=True,counts=manifest['counts'],iterations=374,initial_protected_case_ids=INITIAL,model_loaded=False)

def host_setup(settings,manifest,directory,transition_hook=None):
    import torch
    from lrp_editing.evolution.runtime import EditingHost
    torch.set_num_threads(settings.threads);torch.cuda.set_per_process_memory_fraction(0.65,0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return EditingHost(settings,manifest,directory,transition_hook=transition_hook)

def transition(event):
    if event.event_type in ('IterationStarted','IterationCompleted','TrainingProtectionFrozen','TrainingProtectionDecided',
        'HistoricalCasePassed','HistoryAcceptanceDecided','EvolutionRecorded','EvaluationStarted','EvaluationCompleted','RunStarted','RunCompleted'):
        free=shutil.disk_usage(HERE).free
        value=dict(event=event.event_type,iteration=event.payload.get('iteration'),operation_id=event.operation_id,
            at=d.now(),disk_free_bytes=free)
        if event.event_type=='EvolutionRecorded':value.update(accepted=event.payload.get('accepted'),candidate_id=event.payload.get('candidate_id'))
        d.atomic(HERE/'progress.json',value)
        if event.event_type in ('IterationStarted','IterationCompleted'):
            with (HERE/'resource_usage.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\n')
            if free<8*1024**3:raise RuntimeError('Less than8GiB available; pause before storage exhaustion')

def run(resume=False):
    import fcntl
    d.arm_deadline();settings=runtime();d.readiness();data=verify_inputs()
    from lrp_editing.evolution.settings import validate_prepared
    from lrp_editing.evolution.provider import AstraProvider
    from lrp_editing.editor_policy import require_current_editor
    from lrp_editing.weights import tensor_hash
    from autosaddler.v2.core.run_state import RunState
    from autosaddler.v2.core.serde import evaluation_from
    from lrp_editing.evaluation import metrics
    from bootstrap_seed import bootstrap_seed
    require_current_editor(settings.editing.editor);manifest=validate_prepared(settings)
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/'.run.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (HERE/'completed.json').exists():return validate_completion()
        if (RESULTS/'events.jsonl').exists() and not resume:raise RuntimeError('Existing run requires --resume')
        host=host_setup(settings,manifest,RESULTS,transition)
        try:
            base={n:tensor_hash(p) for n,p in host.weights.parameters.items()}
            freeze(RESULTS/'base_parameter_hashes.json',base);bootstrap_seed(host)
            result=host.build_engine(AstraProvider(host)).run()
            if result.iterations!=374:raise RuntimeError('Not all374 replay transactions completed')
            state=RunState.replay(host.store.events())
            if result.selected_candidate_id!=state.current_accepted_candidate_id:raise RuntimeError('Final selection is not formal incumbent')
            if any(e.event_type=='EvaluationCompleted' and e.payload['evaluation']['purpose']=='development' for e in host.store.events()):
                raise RuntimeError('Unexpected DEV evaluation in history-only campaign')
            host.space.checkout(result.selected_candidate_id)
            changed=[n for n,p in host.weights.parameters.items() if tensor_hash(p)!=base[n]]
            outside=[n for n in changed if not re.search(r'\.layers\.(12|13|14)\.',n)]
            if outside:raise RuntimeError('Edited outside middle three layers')
            d.atomic(RESULTS/'weight_audit.json',dict(complete=True,changed_weights=changed,outside_allowed_layers=outside))
            checkpoint=host.space.export_selected(result.selected_candidate_id)
            events=host.store.events_of_type('TestEvaluationCompleted')
            if len(events)!=1:raise RuntimeError('Expected one final TEST evaluation')
            evaluated=evaluation_from(events[0].payload['evaluation'])
            if evaluated.candidate_id!=result.selected_candidate_id or list(evaluated.requested_case_ids)!=data['fixed_splits']['test']:
                raise RuntimeError('TEST identity mismatch')
            rows=[host.read_artifact(o.output) for o in evaluated.observations]
            if len(rows)!=162:raise RuntimeError('Incomplete TEST')
            d.atomic(RESULTS/'selected_test.json',dict(candidate_id=result.selected_candidate_id,records=rows,metrics=metrics(rows)))
            accepted=[e for e in host.store.events_of_type('EvolutionRecorded') if e.payload.get('accepted')]
            summary=dict(complete=True,iterations=374,epochs=1,counts=data['counts'],preserved_prefix=data['preserved_prefix'],
                selected_candidate_id=result.selected_candidate_id,accepted_transactions=len(accepted),
                protected_case_ids=list(state.protected_case_ids),selected_test=metrics(rows),
                development_used_for_selection=False,test_used_for_selection=False,
                method='target pass + at most1 total failed historical case; include passed skips; noDEV')
            d.atomic(RESULTS/'final_summary.json',summary)
            files=['events.jsonl','result.json','selected_checkpoint.json','final_summary.json','selected_test.json',
                'base_parameter_hashes.json','weight_audit.json','seed_reuse.json']
            cp=d.contained(Path(checkpoint['checkpoint']),RESULTS)
            files += [(cp/name).relative_to(RESULTS).as_posix() for name in ('manifest.json','weights.safetensors')]
            d.atomic(HERE/'completed.json',dict(complete=True,iterations=374,epochs=1,counts=data['counts'],
                completed_at=d.now(),selected_candidate_id=result.selected_candidate_id,readiness_sha256=d.readiness(),
                artifact_sha256={name:d.sha(RESULTS/name) for name in files}))
            return validate_completion()
        finally:host.backend.close()

def validate_completion():
    value=d.load(HERE/'completed.json')
    if (value.get('complete') is not True or value.get('iterations')!=374 or value.get('epochs')!=1
        or value.get('counts')!={'train':379,'development':0,'test':162}):raise RuntimeError('Incomplete campaign')
    if value['readiness_sha256']!=d.readiness():raise RuntimeError('Readiness changed')
    d.verify_files(RESULTS,value['artifact_sha256'])
    for name in ('final_summary.json','selected_checkpoint.json'):
        v=d.load(RESULTS/name)
        if v.get('selected_candidate_id',v.get('candidate_id'))!=value['selected_candidate_id']:raise RuntimeError('Checkpoint identity mismatch')
    return dict(complete=True,iterations=374,epochs=1,selected_candidate_id=value['selected_candidate_id'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','validate']);p.add_argument('--resume',action='store_true');args=p.parse_args()
    print(json.dumps(run(args.resume) if args.action=='run' else prepare() if args.action=='prepare' else validate_completion(),indent=2),flush=True)
