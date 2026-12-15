"""Standalone, explicitly authorized TEST of the paused accepted checkpoint.

This does not construct an experiment host, append source events, forge completion,
or call the normal engine TEST gate. All new artifacts belong to this job root.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback
from uuid import uuid4

APPROVED_ROOT = Path('/data/rongyuan/lrp_model_editing')
JOB_NAME = 'qwen17_phase2_test_20261210'
SOURCE_NAME = 'qwen17_single_case_repair_phase2_20261210'
EXPECTED_CANDIDATE = None
BASE_KEY = '__base_fingerprint__'
DIGEST = re.compile(r'sha256:[0-9a-f]{64}\Z')
ALLOWED_TENSOR = re.compile(r'^model\.layers\.(12|13|14)\.')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def object_sha(value):
    return sha_bytes(canonical(value).encode())


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == 'posix':
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode())


def contained(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise RuntimeError(f'Path escapes permitted root: {path}')
    return path


def environment_values(root):
    root = Path(root).resolve()
    directories = {
        'TMPDIR':'temp', 'TMP':'temp', 'TEMP':'temp', 'XDG_CACHE_HOME':'cache/xdg',
        'XDG_CONFIG_HOME':'cache/config', 'HF_HOME':'cache/huggingface',
        'TORCH_HOME':'cache/torch', 'VLLM_CACHE_ROOT':'cache/vllm',
        'VLLM_CONFIG_ROOT':'cache/vllm_config', 'TRITON_CACHE_DIR':'cache/triton',
        'TORCHINDUCTOR_CACHE_DIR':'cache/inductor', 'CUDA_CACHE_PATH':'cache/cuda',
        'MPLCONFIGDIR':'cache/matplotlib', 'NUMBA_CACHE_DIR':'cache/numba',
        'HF_HUB_CACHE':'cache/huggingface/hub', 'TRANSFORMERS_CACHE':'cache/huggingface/transformers',
    }
    return {key:str(contained(root/value,root)) for key,value in directories.items()}


def configure_environment(root, source):
    values = environment_values(root)
    for value in values.values():
        Path(value).mkdir(parents=True, exist_ok=True)
    os.environ.update(values)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONSAFEPATH='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1', VLLM_DO_NOT_TRACK='1')
    os.environ.pop('QWEN17_RUN_ROOT', None)
    os.environ['QWEN17_TEST_ROOT'] = str(root)
    paths = [source/'verified_implementation/code/src', source/'verified_implementation/code', source/'verified_implementation/code/external/AutoSaddler/src']
    os.environ['PYTHONPATH'] = os.pathsep.join(str(p) for p in paths)
    sys.path[:0] = [str(p) for p in paths]
    sys.dont_write_bytecode = True
    tempfile.tempdir = values['TMPDIR']
    os.chdir(root)
    if len(os.fsencode(root/'temp'/('vl-'+'0'*12)/'engine.sock')) >= 108:
        raise RuntimeError('Job root makes vLLM UNIX socket path too long')


@contextmanager
def exclusive_lock(path, *, existing=False):
    import fcntl
    path = Path(path)
    if not existing:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('r+b' if existing else 'a+b') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another process holds {path}') from error
        try:
            yield handle
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def assert_source_stopped(source):
    excluded = {os.getpid()}
    pid = os.getppid()
    while pid > 1 and pid not in excluded:
        excluded.add(pid)
        try:
            tail = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
            pid = int(tail[1])
        except (OSError, ValueError, IndexError):
            break
    live = []
    needle = str(source).encode()
    tag = b'QWEN17_RUN_ROOT='+needle
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) in excluded:
            continue
        try:
            tail = (entry/'stat').read_text().rsplit(')',1)[1].split()
            if tail[0] in ('Z','X'):
                continue
            command = (entry/'cmdline').read_bytes()
            try:
                tagged = tag in (entry/'environ').read_bytes().split(b'\0')
            except PermissionError:
                tagged = False
            if tagged or needle in command:
                live.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    if live:
        raise RuntimeError(f'Source experiment processes remain live: {live}')


def verify_pause(source, marker):
    source = Path(source).resolve()
    if (marker.get('paused') is not True or marker.get('source') != str(source)
            or not DIGEST.fullmatch(marker.get('selected_candidate_id', ''))):
        raise RuntimeError('Invalid source/candidate pause marker')
    stop = read_json(contained(source/marker['stop_receipt'], source))
    if (stop.get('schema') != 'selection-boundary-stop/v1' or stop.get('finalized') is not True
            or file_sha(source/marker['stop_receipt']) != marker['stop_receipt_sha256']
            or stop.get('journal_sha256') != marker['source_events_sha256']
            or stop.get('locks_free') is not True or stop.get('descendants_quiescent') is not True):
        raise RuntimeError('Uncertified source stop')
    wall = read_json(source/'control/wall15min/status.json')
    if wall.get('status') != 'paused' or not (source/'control/wall15min/pause.json').exists():
        raise RuntimeError('Source training is not persistently paused')
    raw = (source/'results/epoch1/events.jsonl').read_bytes()
    if sha_bytes(raw) != marker['source_events_sha256'] or not raw.endswith(b'\n'):
        raise RuntimeError('Stopped source journal changed or has a partial tail')
    events = [json.loads(line) for line in raw.splitlines()]
    if [e['sequence'] for e in events] != list(range(1, len(events)+1)):
        raise RuntimeError('Noncontiguous source journal')
    completed = [e['payload']['iteration'] for e in events if e['event_type']=='IterationCompleted']
    started = [e['payload']['iteration'] for e in events if e['event_type']=='IterationStarted']
    if completed != started or completed != list(range(stop['first_new_iteration'])):
        raise RuntimeError('Not the certified completed transaction boundary')
    if any(e['event_type'] in ('OptimizationCompleted','RunCompleted','TestEvaluationStarted','TestEvaluationCompleted') for e in events):
        raise RuntimeError('Unexpected final optimization or TEST event in source')
    if file_sha(source/'readiness.json') != marker['readiness_sha256']:
        raise RuntimeError('Original source release changed')
    global EXPECTED_CANDIDATE
    EXPECTED_CANDIDATE = marker['selected_candidate_id']
    return events, dict(completed_local_iterations=completed, completed_count=len(completed),
        first_new_iteration=stop['first_new_iteration'], source_events_sha256=sha_bytes(raw),
        source_event_count=len(events), source_last_sequence=events[-1]['sequence'])


def choose_candidate(state, development_ids):
    from autosaddler.v2.core.policies import full_development_score
    candidate_id = state.current_accepted_candidate_id
    if (candidate_id not in state.accepted_candidate_ids
            or candidate_id != EXPECTED_CANDIDATE):
        raise RuntimeError('Latest formally accepted checkpoint differs from frozen pause selection')
    candidate = state.candidates[candidate_id]
    evaluation = state.accepted_development_evaluations.get(candidate_id)
    if evaluation is None or evaluation.candidate_id != candidate_id or len(development_ids) != 189:
        raise RuntimeError('Current incumbent lacks its complete accepted DEV receipt')
    full_development_score(evaluation, tuple(development_ids), 1)
    return candidate, evaluation


def freeze_selection(path, selection, *, resume=False):
    path = Path(path)
    if path.exists():
        if not resume:
            raise RuntimeError('Frozen selection exists; use --resume to verify and continue')
        if read_json(path) != selection:
            raise RuntimeError('Frozen selection differs; refusing checkpoint or protocol drift')
    else:
        atomic_json(path,selection)
    return selection


def copy_candidate(source_results, work, candidate_id):
    source_results, work = Path(source_results).resolve(), Path(work).resolve()
    if not DIGEST.fullmatch(candidate_id):
        raise RuntimeError('Invalid candidate identity')
    candidate_path = contained(source_results/'candidates'/candidate_id[7:]/'candidate.json', source_results)
    components = read_json(candidate_path)
    if 'sha256:'+object_sha(components) != candidate_id or not components.get(BASE_KEY):
        raise RuntimeError('Candidate content hash or base fingerprint is invalid')
    changed = sorted(name for name,value in components.items() if name!=BASE_KEY and value!='base')
    for name in changed:
        if not ALLOWED_TENSOR.match(name):
            raise RuntimeError(f'Changed tensor lies outside allowed layers12/13/14: {name}')
        if not isinstance(components[name],str) or not DIGEST.fullmatch(components[name]):
            raise RuntimeError('Invalid tensor blob digest')
    relatives = [candidate_path.relative_to(source_results), candidate_path.with_name('lineage.json').relative_to(source_results)]
    relatives += [Path('tensor_blobs')/(digest[7:]+'.safetensors') for digest in sorted({components[n] for n in changed})]
    hashes = {}
    for relative in relatives:
        path = contained(source_results/relative,source_results)
        digest = file_sha(path)
        if relative.parts[0]=='tensor_blobs' and digest != relative.stem:
            raise RuntimeError('Tensor blob checksum mismatch')
        hashes[relative.as_posix()] = digest
    for relative, digest in hashes.items():
        destination = contained(work/relative,work)
        if destination.exists():
            if file_sha(destination)!=digest:
                raise RuntimeError('Copied artifact checksum mismatch')
        else:
            atomic_bytes(destination,contained(source_results/relative,source_results).read_bytes())
        if file_sha(destination)!=digest:
            raise RuntimeError('Artifact changed while copying')
    return {'candidate_id':candidate_id,'base_fingerprint':components[BASE_KEY],
        'changed_names':changed,'file_sha256':hashes}


def validate_record(row, case):
    if (row.get('case_id')!=case.case_id or row.get('case_fingerprint')!=case.fingerprint
            or row.get('input')!=case.to_dict()):
        raise RuntimeError('TEST record case identity or input differs')
    generation=row.get('generation',{})
    provenance=generation.get('provenance',{})
    expected={'backend':'vllm','dtype':'float32','max_new_tokens':2048,'enable_thinking':False,'seed':0,'lrp_patched':False}
    if any(provenance.get(k)!=v for k,v in expected.items()):
        raise RuntimeError('TEST generation lacks required vLLM FP32 provenance')
    if provenance.get('protocol') not in ('hybrid-vllm/v1','shared-tf-lrp/v1'):
        raise RuntimeError('Unknown vLLM provenance protocol')
    ids=generation.get('token_ids')
    if (generation.get('case_id')!=case.case_id or not isinstance(ids,list) or not ids or len(ids)>2048
            or any(type(i) is not int or i<0 for i in ids) or generation.get('generated_tokens')!=len(ids)
            or generation.get('finish_reason') not in ('eos','length')
            or generation.get('finish_reason')=='length' and len(ids)!=2048
            or not isinstance(generation.get('response'),str) or not isinstance(generation.get('raw_response'),str)):
        raise RuntimeError('Invalid actual generated-token record')
    model_input=row.get('model_input',{})
    inputs=model_input.get('input_token_ids')
    if (not isinstance(model_input.get('rendered_prompt'),str) or not isinstance(inputs,list) or not inputs
            or any(type(i) is not int or i<0 for i in inputs) or model_input.get('attention_mask')!=[1]*len(inputs)):
        raise RuntimeError('Missing exact model input tokens')
    count=len(case.to_dict()['instruction_id_list'])
    for mode in ('strict','loose'):
        values=row.get('score',{}).get(mode+'_instructions')
        if (not isinstance(values,list) or len(values)!=count or any(type(v) is not bool for v in values)
                or type(row['score'].get(mode+'_prompt')) is not bool or row['score'][mode+'_prompt']!=all(values)):
            raise RuntimeError('Invalid TEST strict/loose score receipt')


def evaluate_cases(root, cases, selection, generate, *, prefetch=None):
    root=Path(root); directory=root/'cases'; directory.mkdir(parents=True,exist_ok=True)
    paths={case.case_id:directory/(sha_bytes(case.case_id.encode())+'.json') for case in cases}
    expected_paths=set(paths.values())
    if any(p not in expected_paths for p in directory.glob('*.json')):
        raise RuntimeError('Unexpected per-case receipt outside frozen TEST set')
    rows={}
    identity={'candidate_id':selection['candidate_id'],'evaluation_protocol_sha256':selection['evaluation_protocol_sha256']}
    for case in cases:
        path=paths[case.case_id]
        if not path.exists():
            continue
        receipt=read_json(path)
        if any(receipt.get(k)!=v for k,v in identity.items()):
            raise RuntimeError('Per-case candidate/protocol identity differs')
        row=receipt.get('record')
        if not isinstance(row,dict) or object_sha(row)!=receipt.get('record_sha256'):
            raise RuntimeError('Per-case record checksum mismatch')
        validate_record(row,case)
        rows[case.case_id]=row
    pending=tuple(case for case in cases if case.case_id not in rows)
    atomic_json(root/'status.json',{'phase':'generating','complete':False,'candidate_id':selection['candidate_id'],
        'completed_cases':len(rows),'total_cases':len(cases),'pending_cases':len(pending)})
    if pending and prefetch:
        prefetch(pending)
    for case in pending:
        row=json.loads(canonical(generate(case)))
        validate_record(row,case)
        atomic_json(paths[case.case_id],{**identity,'record':row,'record_sha256':object_sha(row)})
        rows[case.case_id]=row
        atomic_json(root/'status.json',{'phase':'generating','complete':False,'candidate_id':selection['candidate_id'],
            'completed_cases':len(rows),'total_cases':len(cases),'last_case_id':case.case_id})
    return [rows[case.case_id] for case in cases]


def build_result(rows,cases,selection,baseline):
    from lrp_editing.evaluation import metrics, paired_comparison
    if len(cases)!=162 or len(rows)!=162 or [r['case_id'] for r in rows]!=selection['test_case_ids']:
        raise RuntimeError('TEST completion requires exactly162 records in frozen order')
    for row,case in zip(rows,cases,strict=True):
        validate_record(row,case)
    comparison=None
    if baseline is not None:
        if (baseline.get('candidate_id')!=selection['seed_candidate_id']
                or baseline.get('evaluation_protocol_sha256')!=selection['evaluation_protocol_sha256']
                or not isinstance(baseline.get('records'),list)
                or [r.get('case_id') for r in baseline['records']]!=selection['test_case_ids']):
            raise RuntimeError('Existing baseline has incompatible identity or protocol')
        for row,case in zip(baseline['records'],cases,strict=True):
            validate_record(row,case)
        comparison=paired_comparison(baseline['records'],rows)
        comparison['changed_cases']=[{'case_id':after['case_id'],'before':before,'after':after}
            for before,after in zip(baseline['records'],rows,strict=True)
            if before['generation']['response']!=after['generation']['response'] or before['score']!=after['score']]
    return {'schema':'paused-checkpoint-test/v1','complete':True,'candidate_id':selection['candidate_id'],
        'evaluation_protocol_sha256':selection['evaluation_protocol_sha256'],'metrics':metrics(rows),
        'comparison':comparison,'baseline_generated':False,'records':rows}


def verify_frozen_files(source, marker):
    readiness=read_json(source/'readiness.json')
    if readiness.get('ready') is not True or file_sha(source/'readiness.json')!=marker['readiness_sha256']:
        raise RuntimeError('Frozen source readiness is invalid')
    for relative,digest in readiness['file_sha256'].items():
        if file_sha(contained(source/relative,source))!=digest:
            raise RuntimeError(f'Frozen source file changed: {relative}')
    model_provenance=read_json(source/'model_provenance.json')
    for absolute,digest in model_provenance['source_sha256'].items():
        if file_sha(contained(absolute,APPROVED_ROOT))!=digest:
            raise RuntimeError(f'Immutable model source changed: {absolute}')


def prepare(root,source,marker_path,*,resume=False,baseline_path=None):
    from autosaddler.v2.core.events import RunEvent
    from autosaddler.v2.core.run_state import RunState
    from autosaddler.v2.core.serde import record
    from lrp_editing.evolution.settings import load_settings
    from lrp_editing.data import Dataset
    marker=read_json(marker_path)
    events,audit=verify_pause(source,marker)
    verify_frozen_files(source,marker)
    manifest=read_json(source/'manifest.json')
    if len(manifest['splits']['test'])!=162 or len(set(manifest['splits']['test']))!=162:
        raise RuntimeError('Frozen TEST split must contain162 unique cases')
    if set(manifest['splits']['test']) & (set(manifest['splits']['train'])|set(manifest['splits']['development'])):
        raise RuntimeError('Frozen TEST split overlaps optimization cases')
    state=RunState.replay(tuple(RunEvent.from_mapping(e) for e in events))
    candidate,evaluation=choose_candidate(state,manifest['splits']['development'])
    settings=load_settings(source/'evolution.json'); cfg=settings.editing
    if (cfg.model.backend!='vllm' or cfg.model.dtype!='float32' or cfg.model.device!='cuda:0'
            or cfg.generation.max_new_tokens!=2048 or cfg.generation.enable_thinking is not False
            or cfg.generation.seed!=0 or cfg.weights.allowed_layers!=(12,13,14)
            or settings.require_development_improvement is not True):
        raise RuntimeError('Source inference or acceptance settings differ from authorized protocol')
    for path in (cfg.model.name_or_path,cfg.data.path,cfg.data.evaluator_root,cfg.data.nltk_data,cfg.model.vllm_python):
        contained(path,APPROVED_ROOT)
    dataset=Dataset.load(cfg.data.path); cases=dataset.select(manifest['splits']['test'])
    artifact=copy_candidate(source/'results/epoch1',root/'work',candidate.candidate_id)
    relative=f'candidates/{candidate.candidate_id[7:]}/candidate.json'
    if candidate.artifact.uri!=relative or candidate.artifact.sha256!='sha256:'+artifact['file_sha256'][relative]:
        raise RuntimeError('Selected candidate event artifact hash disagrees with copied checkpoint')
    protocol={'backend':'vllm','dtype':'float32','temperature':0.0,'top_p':1.0,'max_new_tokens':2048,
        'enable_thinking':False,'seed':0,'lrp':False,'official_checker':True,
        'vllm_max_model_len':cfg.model.vllm_max_model_len,'vllm_max_num_seqs':cfg.model.vllm_max_num_seqs,
        'model_provenance_sha256':file_sha(source/'model_provenance.json'),
        'data_protocol_sha256':file_sha(source/'data_protocol.json'),'dataset_sha256':dataset.fingerprint,
        'test_cases':[{'case_id':c.case_id,'fingerprint':c.fingerprint} for c in cases]}
    frozen={'schema':'paused-checkpoint-selection/v1','source':str(source),'candidate_id':candidate.candidate_id,
        'seed_candidate_id':read_json(source/'results/epoch1/seed_reuse.json')['original_candidate_id'],
        'phase_seed_candidate_id':state.accepted_candidate_ids[0],'development_evaluation':record(evaluation),
        'development_strict_passed':int(sum(o.score for o in evaluation.observations)),'development_total':189,'selection_policy':'latest_formally_accepted_incumbent',
        'pause_marker_sha256':file_sha(marker_path),'pause_audit':audit,'artifacts':artifact,
        'readiness_sha256':marker['readiness_sha256'],'test_case_ids':[c.case_id for c in cases],
        'test_case_ids_sha256':object_sha([c.case_id for c in cases]),'evaluation_protocol':protocol,
        'evaluation_protocol_sha256':object_sha(protocol),'worker_sha256':file_sha(__file__),
        'source_config_sha256':{name:file_sha(source/name) for name in
            ('editing.json','evolution.json','manifest.json','data_protocol.json','model_provenance.json')},
        'existing_baseline':{'path':str(baseline_path),'sha256':file_sha(baseline_path)} if baseline_path else None}
    freeze_selection(root/'selection.json',frozen,resume=resume)
    atomic_json(root/'preflight.json',{'complete':True,'model_loaded':False,'selection_sha256':file_sha(root/'selection.json'),
        'candidate_id':candidate.candidate_id,'development_strict_passed':int(sum(o.score for o in evaluation.observations)),'development_total':189,
        'test_count':162,'artifact_file_count':len(artifact['file_sha256']),'changed_tensor_count':len(artifact['changed_names'])})
    return settings,dataset,cases,frozen


def run(root,source,marker_path,*,resume=False,validate_only=False,baseline_path=None):
    configure_environment(root,source)
    with ExitStack() as stack:
        stack.enter_context(exclusive_lock(root/'control/test.lock'))
        stack.enter_context(exclusive_lock(source/'control/lifetime.lock',existing=True))
        stack.enter_context(exclusive_lock(source/'results/epoch1/.run.lock',existing=True))
        assert_source_stopped(source)
        settings,dataset,cases,selection=prepare(root,source,marker_path,resume=resume,baseline_path=baseline_path)
        if validate_only:
            atomic_json(root/'status.json',{'phase':'validated','complete':False,'model_loaded':False,'candidate_id':selection['candidate_id']})
            return {'validated':True,'model_loaded':False,'candidate_id':selection['candidate_id']}
        baseline=read_json(baseline_path) if baseline_path else None
        # Validate any optional baseline before model construction or generation.
        if baseline is not None:
            build_result(baseline.get('records',[]),cases,dict(selection,test_case_ids=selection['test_case_ids']),baseline)
        import torch
        from lrp_editing.backends import build_backend
        from lrp_editing.evaluation import OfficialIFEval
        from lrp_editing.evolution.space import EvolutionWeightStore, WeightSpace
        from lrp_editing.evolution.runtime import generation_record
        import lrp_editing.vllm_client as vllm_client
        vllm_client.APPROVED_ROOT=root
        torch.set_num_threads(settings.threads)
        torch.cuda.set_per_process_memory_fraction(0.65,0)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cfg=settings.editing
        model_cfg=replace(cfg.model,shared_lrp=False,cache_dir=str(root/'cache/huggingface'),vllm_work_dir=str(root/'runtime/vllm'))
        atomic_json(root/'status.json',{'phase':'loading_checkpoint','complete':False,'candidate_id':selection['candidate_id']})
        backend=build_backend(model_cfg,cfg.generation)
        try:
            weights=EvolutionWeightStore(backend.model,backend.identity,root/'work/runtime',cfg.weights)
            if weights.base_fingerprint!=selection['artifacts']['base_fingerprint']:
                raise RuntimeError('Loaded base model fingerprint disagrees with frozen candidate')
            space=WeightSpace(weights,backend,root/'work')
            space.checkout(selection['candidate_id'])
            changed=sorted(weights.changed_names())
            if changed!=selection['artifacts']['changed_names'] or any(not ALLOWED_TENSOR.match(n) for n in changed):
                raise RuntimeError('Actual changed tensors disagree with selected layer-scoped checkpoint')
            if space.capture()!=space.components(selection['candidate_id']):
                raise RuntimeError('Loaded numerical checkpoint does not reproduce selected component map')
            if getattr(backend,'resident_attributor',None) is not None:
                raise RuntimeError('Standalone TEST unexpectedly initialized LRP')
            evaluator=OfficialIFEval(cfg.data.evaluator_root,cfg.data.nltk_data)
            rows=evaluate_cases(root,cases,selection,lambda case:generation_record(backend,evaluator,case),prefetch=backend.prefetch)
            dataset.assert_unchanged()
            if file_sha(source/'results/epoch1/events.jsonl')!=selection['pause_audit']['source_events_sha256']:
                raise RuntimeError('Source history changed during standalone TEST')
            result=build_result(rows,cases,selection,baseline)
            result['selection_sha256']=file_sha(root/'selection.json')
            result['source_history_unchanged']=True
            atomic_json(root/'result.json',result)
            atomic_json(root/'status.json',{'phase':'complete','complete':True,'completed_cases':162,
                'candidate_id':selection['candidate_id'],'metrics':result['metrics'],'result_sha256':file_sha(root/'result.json')})
            return {'complete':True,'candidate_id':selection['candidate_id'],'metrics':result['metrics']}
        finally:
            backend.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--pause-marker',required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--validate-only','--preflight',action='store_true')
    parser.add_argument('--baseline',type=Path,help='Optional existing provenance-bound baseline; never generated')
    args=parser.parse_args()
    root,source=args.root.resolve(),args.source.resolve()
    if os.name!='posix' or root!=APPROVED_ROOT/'runs'/JOB_NAME or source!=APPROVED_ROOT/'runs'/SOURCE_NAME:
        raise RuntimeError('Worker requires the exact authorized Linux source and standalone job directories')
    marker=contained(args.pause_marker,root)
    baseline=contained(args.baseline,APPROVED_ROOT) if args.baseline else None
    root.mkdir(parents=True,exist_ok=True)
    try:
        value=run(root,source,marker,resume=args.resume,validate_only=args.validate_only,baseline_path=baseline)
        atomic_json(root/'exit.json',{'exit_code':0,'finished_at':datetime.now(timezone.utc).isoformat(),**value})
        print(json.dumps(value,sort_keys=True),flush=True)
    except BaseException as error:
        atomic_json(root/'status.json',{'phase':'failed','complete':False,'error':f'{type(error).__name__}: {error}'})
        atomic_json(root/'exit.json',{'exit_code':1,'finished_at':datetime.now(timezone.utc).isoformat(),
            'error':f'{type(error).__name__}: {error}','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
