"""Frozen user-approved history-only campaign; no development selection or gate."""
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT='/data/rongyuan/lrp_model_editing'
REMOTE=ROOT+'/runs/qwen17_history_only_20261212'
SEED='sha256:45d47d847d101b8a588de84f91f57191ce75b4a46843fc549fafbf560d25b923'
INITIAL=['2467','2475','3041','3223']
PREFIX=['3041','2475','3223','2467','1691']
PROTECTION_ID='sha256:'+hashlib.sha256(b'epoch1:seed:training-protection').hexdigest()

def rebase(value):
    if isinstance(value,str):
        return re.sub(re.escape(ROOT)+r'/runs/qwen17_single_case_repair[^/]*',REMOTE,value)
    if isinstance(value,list):return [rebase(v) for v in value]
    if isinstance(value,dict):return {k:rebase(v) for k,v in value.items()}
    return value

def build_configs(old_editing,old_evolution,old_protocol):
    editing,evolution=rebase(copy.deepcopy(old_editing)),rebase(copy.deepcopy(old_evolution))
    train=old_protocol['training_order']+old_evolution['fixed_splits']['development']
    splits={'train':train,'development':[],'test':old_evolution['fixed_splits']['test']}
    editing['data']['path']=REMOTE+'/data/input_data.jsonl'
    editing['data']['edit_case_ids']=list(train)
    evolution.update(fixed_splits=splits,training_batches=[[c] for c in train],training_batch_offset=5,
        require_development_improvement=False,history_only_acceptance=True,
        training_protection_max_failures=1,protect_skipped_cases=True,development_size=0,
        initial_protected_case_ids=INITIAL,initial_protection_evaluation_id=PROTECTION_ID)
    evolution.pop('development_max_prompt_regression',None)
    protocol={k:copy.deepcopy(old_protocol[k]) for k in ('budget','file_sha256','historical_identity','evaluation_note')}
    protocol.update(schema='qwen17-history-only/v1',counts={'train':379,'development':0,'test':162},
        fixed_splits=splits,training_order=train,training_batch_offset=5,remaining_transactions=374,
        iterations=374,epochs=1,batch_size=1,allowed_layers=[12,13,14],
        initial_candidate_id=SEED,initial_protected_case_ids=INITIAL,preserved_prefix=PREFIX,
        processed_failed_case_ids=['1691'],first_replayed_case_id='2386',source_iteration=4,
        acceptance='target passes AND at most one total current failure in the full cumulative historical pool',
        protection_pool='all processed-and-passed cases, including already-passing skips; never remove a case',
        final_selection='current accepted incumbent',test_used_for_selection=False,
        development_used_for_selection=False,training_order_policy='old TRAIN190 order then old DEV189 order',
        budget_reset_reason='new user-authorized protocol replay from2386; preserved prefix is not rerun')
    validate_protocol(editing,evolution,protocol)
    return editing,evolution,protocol

def validate_protocol(e,v,d):
    s=v['fixed_splits']; order=d['training_order']
    if ({k:len(x) for k,x in s.items()}!={'train':379,'development':0,'test':162}
        or len(set(c for ids in s.values() for c in ids))!=541 or s!=d['fixed_splits']
        or s['train']!=order or order[:6]!=PREFIX+['2386']
        or v['training_batches']!=[[c] for c in order] or v['training_batch_offset']!=5
        or d['remaining_transactions']!=374):raise ValueError('Training/test plan or replay boundary changed')
    if (v['epochs']!=1 or v['batch_size']!=1 or v['development_size']!=0
        or v['require_development_improvement'] is not False or not v['require_training_protection']
        or v['history_only_acceptance'] is not True or v['protect_skipped_cases'] is not True
        or type(v['training_protection_max_failures']) is not int or v['training_protection_max_failures']!=1
        or 'development_max_prompt_regression' in v or v['initial_protected_case_ids']!=INITIAL
        or v['initial_protection_evaluation_id']!=PROTECTION_ID):raise ValueError('History-only acceptance policy changed')
    if (e['weights']['allowed_layers']!=[12,13,14] or e['model']['name_or_path']!=ROOT+'/models/Qwen3-1.7B'
        or e['model']['dtype']!='float32' or not e['model']['shared_lrp'] or e['model']['backend']!='vllm'
        or e['data']['edit_case_ids']!=order or e['data']['holdout_case_ids']
        or e['generation']!={'enable_thinking':False,'max_new_tokens':2048,'seed':0}
        or v['parent_selection_mode']!='event_triggered' or v['parent_selection_failure_threshold']!=5):
        raise ValueError('Existing model, inference, or selection protocol changed')

def validate_prefix(audit):
    if audit['seed']['record']['candidate_id']!=SEED:raise ValueError('Wrong replay seed')
    events=audit['prefix']; protected=['3041']; failed=[]
    for i,cid in enumerate(PREFIX[1:]):
        close=[x for x in events if x['type']=='IterationCompleted' and x['payload']['iteration']==i]
        before=[x for x in events if x['type']=='train_before' and x['payload']['case_ids']==[cid]]
        if len(close)!=1 or len(before)!=1:raise ValueError('Incomplete preserved prefix')
        p=close[0]['payload']; evidence=before[0]['payload']
        if p['resulting_candidate_id']!=SEED or p['accepted'] is not False or evidence['candidate_id']!=SEED:
            raise ValueError('Preserved prefix changed incumbent')
        obs=evidence['observations']
        if len(obs)!=1 or obs[0]['case_id']!=cid:raise ValueError('Invalid source case evidence')
        passed=obs[0]['score']==1.0 and obs[0]['disposition']=='success'
        if cid!='1691':
            if not passed or p['outcome']!='no_training_failures':raise ValueError('Source skip is not an official pass')
            protected.append(cid)
        else:
            if passed or p['outcome']!='mutation_rejected':raise ValueError('Source failed case changed')
            failed.append(cid)
    if sorted(protected)!=INITIAL:raise ValueError('Initial historical pool changed')
    return {'seed_candidate_id':SEED,'preserved_prefix':PREFIX,'protected_case_ids':INITIAL,
        'processed_failed_case_ids':failed,'replay_case_id':'2386','new_rollouts':0}

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    source=here/'provenance/source_run'
    if not source.exists():source=here/'source_snapshot'
    args=[json.loads((source/n).read_text()) for n in ('editing.json','evolution.json','data_protocol.json')]
    for name,value in zip(('editing.json','evolution.json','data_protocol.json'),build_configs(*args)):
        (here/name).write_text(json.dumps(value,indent=2)+'\n')
