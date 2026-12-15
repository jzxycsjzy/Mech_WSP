"""Publish paired endpoint comparisons only after all ten verified completions."""
import json
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS=['all','middle50','middle_third','middle3','late3']
MODES=['online_lrp','no_lrp']
LABELS={'all':'全部层 L0–27','middle50':'中间50% L7–20','middle_third':'中间1/3 L9–17',
        'middle3':'中间三层 L12–14','late3':'末三层 L25–27'}

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)

def checked(rows):
    ids=[row.get('case_id') for row in rows]
    if not ids or len(ids)!=len(set(ids)) or any(not isinstance(i,str) for i in ids):
        raise ValueError('Missing or duplicate case IDs')
    for row in rows:
        score=row.get('score',{})
        if type(score.get('strict_prompt')) is not bool or not row.get('generation'):
            raise ValueError('Incomplete endpoint cannot be summarized')
        rules=score.get('strict_instructions')
        tags=row.get('input',{}).get('instruction_id_list')
        if (not isinstance(rules,list) or not rules or any(type(v) is not bool for v in rules)
                or not isinstance(tags,list) or len(tags)!=len(rules)
                or all(rules)!=score['strict_prompt']):
            raise ValueError('Invalid or inconsistent rule scores')
    return ids

def pair(before,after):
    if checked(before)!=checked(after):raise ValueError('Endpoint case order or coverage differs')
    fixed=[];regressed=[];by_type=defaultdict(lambda:dict(n=0,before=0,after=0))
    for a,b in zip(before,after,strict=True):
        was,now=a['score']['strict_prompt'],b['score']['strict_prompt']
        if now and not was:fixed.append(a['case_id'])
        if was and not now:regressed.append(a['case_id'])
        if a['input']!=b['input'] or a.get('case_fingerprint')!=b.get('case_fingerprint'):
            raise ValueError('Question or instruction identity changed')
        for tag,x,y in zip(a['input']['instruction_id_list'],a['score']['strict_instructions'],b['score']['strict_instructions'],strict=True):
            by_type[tag]['n']+=1;by_type[tag]['before']+=int(x);by_type[tag]['after']+=int(y)
    n=len(before)
    return dict(n=n,before=sum(r['score']['strict_prompt'] for r in before),
        after=sum(r['score']['strict_prompt'] for r in after),fixed=fixed,regressed=regressed,
        net=len(fixed)-len(regressed),delta_percentage_points=100*(len(fixed)-len(regressed))/n,
        per_instruction=dict(by_type),
        response_changed=sum(a['generation']['response']!=b['generation']['response'] for a,b in zip(before,after)),
        length_limited={label:sum(r['generation'].get('finish_reason')=='length' for r in data)
                        for label,data in [('before',before),('after',after)]})

def endpoint_contrasts(original,epoch1,epoch2):
    a=pair(original,epoch1);b=pair(epoch1,epoch2);c=pair(original,epoch2)
    f,r=set(a['fixed']),set(a['regressed'])
    return dict(original_to_epoch1=a,epoch1_to_epoch2=b,original_to_epoch2=c,
        trajectory=dict(retained_epoch1_gains=sorted(f-set(b['regressed'])),
                        lost_epoch1_gains=sorted(f&set(b['regressed'])),
                        persistent_epoch1_damage=sorted(r-set(b['fixed'])),
                        repaired_epoch1_damage=sorted(r&set(b['fixed']))))

def main():
    from study import validate_completion
    protocol=load(HERE/'protocol.json');seeds=load(HERE/'seeds.json')['conditions']
    results={};raw={};original_reference=None
    for mode in MODES:
        for arm in ARMS:
            validate_completion(HERE,mode,arm)
            run=HERE/mode/'arms'/arm/'pilot';done=load(run/'completed.json')
            endpoints={label:load(run/'comparison'/f'{label}.json') for label in ('original','epoch1','epoch2')}
            for label,rows in endpoints.items():
                if checked(rows)!=protocol['splits']['test']:raise ValueError(f'{mode}/{arm}/{label} test coverage')
            identity=[(r['case_id'],r['generation']['token_ids'],r['score']) for r in endpoints['original']]
            if original_reference is None:original_reference=identity
            elif original_reference!=identity:raise ValueError('Original baseline differs across conditions')
            raw[mode+'/'+arm]=endpoints
            train=load(run/'training_comparison.json')
            for label in ('original','epoch1','epoch2'):
                if checked(train[label]['records'])!=protocol['splits']['train']:raise ValueError('Training coverage')
            details=load(run/'comparison/three_way_summary.json')
            if details.get('test_used_for_optimization') is not False:raise ValueError('Test selection barrier not verified')
            test=endpoint_contrasts(**endpoints)
            if abs(test['original_to_epoch1']['after']/162-seeds[mode+'/'+arm]['test'])>1e-12:
                raise ValueError('Epoch 1 endpoint score changed')
            audit=load(run/'weight_audit.json')
            metrics=load(run/'metrics-summary.json')
            results[mode+'/'+arm]=dict(mode=mode,arm=arm,test=test,
                train=endpoint_contrasts(**{label:train[label]['records'] for label in ('original','epoch1','epoch2')}),
                development=details['development'],candidate_ids=details['candidate_ids'],
                elapsed_seconds=done.get('elapsed_seconds'),weight_audit=audit,
                epoch2_optimizer_usage=metrics.get('model_usage',{}),
                usage_scope='Optimizer only; online localizer calls and graph overhead remain in per-arm logs.',
                epoch2_accepted_candidates=metrics.get('accepted_candidate_count'),
                endpoint_reproduction=load(run/'endpoint_reproduction.json'))
    paired={}
    for arm in ARMS:
        online=raw['online_lrp/'+arm];plain=raw['no_lrp/'+arm]
        e1=pair(plain['epoch1'],online['epoch1']);e2=pair(plain['epoch2'],online['epoch2'])
        paired[arm]=dict(epoch1_online_minus_no_lrp=e1,epoch2_online_minus_no_lrp=e2,
            gap_change_percentage_points=e2['delta_percentage_points']-e1['delta_percentage_points'])
    average={k:sum(p[k]['delta_percentage_points'] for p in paired.values())/5
             for k in ('epoch1_online_minus_no_lrp','epoch2_online_minus_no_lrp')}
    summary=dict(complete=True,schema='epoch2-joint-comparison/v1',results=results,lrp_contrasts=paired,
        equal_weight_average_gap_percentage_points=average,
        interpretation=protocol['interpretation'],test_used_for_optimization=False,
        original_endpoints_equal_across_conditions=True)
    lines=['# 第二个 epoch：有／无在线 LRP 的分层对比','',
        '每组从自己第一轮选中的 checkpoint 继续七个同类 mini-batch。第二轮仍只由训练约束和开发集选模；第一轮模型也可保持为最终模型。层号从0开始。','',
        '|流程|编辑范围|训练 E1→E2 /21|开发 E1→E2 /14|测试 E1→E2 /162|新增通过 / 退化|相对原模型净变化|',
        '|---|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        for arm in ARMS:
            r=results[mode+'/'+arm];t=r['test']['epoch1_to_epoch2'];tr=r['train']['epoch1_to_epoch2'];dev=r['development']
            lines.append(f"|{'在线LRP' if mode=='online_lrp' else '无LRP'}|{LABELS[arm]}|{tr['before']}→{tr['after']}|{round(dev['epoch1']*14)}→{round(dev['epoch2']*14)}|{t['before']}→{t['after']}|{len(t['fixed'])} / {len(t['regressed'])}|{r['test']['original_to_epoch2']['net']:+d}|")
    original_count=next(iter(results.values()))['test']['original_to_epoch1']['before']
    lines+=['',f'原模型测试通过 {original_count}/162。新增通过／退化以各组第一轮模型为参照。', '',
        '|编辑范围|LRP优势 E1（百分点）|LRP优势 E2（百分点）|优势变化（百分点）|',
        '|---|---:|---:|---:|']
    for arm,p in paired.items():
        lines.append(f"|{LABELS[arm]}|{p['epoch1_online_minus_no_lrp']['delta_percentage_points']:+.2f}|{p['epoch2_online_minus_no_lrp']['delta_percentage_points']:+.2f}|{p['gap_change_percentage_points']:+.2f}|")
    lines+=['',f"五组等权平均 LRP 优势：{average['epoch1_online_minus_no_lrp']:+.2f} → {average['epoch2_online_minus_no_lrp']:+.2f} 个百分点。",'',
        '历史162题已被反复查看，不是新盲测；每条件仅一次搜索。两套流程保留第一轮各自的提示词和额外定位成本，因此差异属于整套流程，不能单独归因于LRP图。此处不给出搜索重复意义上的显著性结论。','',
        'summary.json 包含各组新增通过、退化、第一轮收益保留与损伤修复、逐规则变化、长度截断和优化器调用成本。在线定位调用与归因开销另存于各组日志，不包含在优化器成本中。完整回答与训练谱系保存在各组 pilot/ 下。','']
    (HERE/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    write(HERE/'summary.json',summary)
    print(json.dumps({'complete':True,'conditions':len(results),'average_gap':average}),flush=True)

if __name__=='__main__':main()
