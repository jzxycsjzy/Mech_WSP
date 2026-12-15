"""Paired, complete-only summary of the frozen random-column study."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

RANDOM = tuple(f'columns_random_{i:02d}' for i in range(3))
CONDITIONS = ('base','edited',*RANDOM)
CLOSURE = ('startend:quotation','detectable_format:json_format','startend:end_checker')
LANGUAGE_SENSITIVITY = ('1779','2908','3130')


def metrics(rows):
    return dict(cases=len(rows), instructions=sum(len(r['input']['instruction_id_list']) for r in rows),
        **{f'{mode}_{unit}':sum(r['score'][mode+'_prompt'] if unit=='prompts' else sum(r['score'][mode+'_instructions']) for r in rows)
            for mode in ('strict','loose') for unit in ('prompts','instructions')})


def transitions(before, after, mode='strict'):
    if len(before)!=len(after):
        raise ValueError('Unequal paired coverage')
    result={k:[] for k in ('gained','lost','changed_responses','changed_tokens','instruction_gains','instruction_losses')}
    for b,a in zip(before,after,strict=True):
        if b['case_id']!=a['case_id'] or b['input']!=a['input']:
            raise ValueError('Mismatched paired cases')
        cid=b['case_id']
        if not b['score'][mode+'_prompt'] and a['score'][mode+'_prompt']:result['gained'].append(cid)
        if b['score'][mode+'_prompt'] and not a['score'][mode+'_prompt']:result['lost'].append(cid)
        if b['generation']['response']!=a['generation']['response']:result['changed_responses'].append(cid)
        if b['generation']['token_ids']!=a['generation']['token_ids']:result['changed_tokens'].append(cid)
        for i,(rid,bp,ap) in enumerate(zip(b['input']['instruction_id_list'],b['score'][mode+'_instructions'],a['score'][mode+'_instructions'],strict=True)):
            if bp!=ap:
                result['instruction_gains' if ap else 'instruction_losses'].append(dict(case_id=cid,index=i,instruction_id=rid))
    result['net']=len(result['gained'])-len(result['lost'])
    return result


def diagnostic(r):
    ids=r['generation']['token_ids']
    grams=Counter(tuple(ids[i:i+4]) for i in range(max(0,len(ids)-3)))
    return dict(tokens=len(ids),finish_reason=r['generation']['finish_reason'],
        max_repeated_token_4gram=max(grams.values(),default=0),
        distinct_token_4gram_fraction=len(grams)/sum(grams.values()) if grams else None,
        comma_count=r['generation']['response'].count(','),quality_flags=r['quality_indicators']['flags'])


def distribution(values):
    return dict(values=values,mean=statistics.mean(values),sample_std=statistics.stdev(values) if len(values)>1 else None,
        minimum=min(values),maximum=max(values),n=len(values))


def analyze(records,controls):
    if tuple(records)!=CONDITIONS:
        raise ValueError('The complete ordered random-column conditions are required')
    result=dict(complete=True,conditions=list(CONDITIONS),splits={},
        norms={c:dict(per_tensor=controls[c]['norms'],combined_frobenius=controls[c]['combined_frobenius'],seed=controls[c]['seed'],
            tensor_sha256=controls[c].get('tensor_sha256'),parameter_hashes=controls[c].get('parameter_hashes')) for c in CONDITIONS},
        column_mapping={c:{name:{key:audit[key] for key in ('source_columns','destination_columns','support_columns',
            'overlap_columns','overlap_count','fixed_points','scale','rounding_residual_frobenius')}
            for name,audit in controls[c]['norms'].items()} for c in RANDOM},
        diagnostic_note='Mechanical repetition and applicable official formatting rules are not semantic quality judgments.',
        interpretation_note='Retrospective fixed-checkpoint comparison on reused historical cases; three unselected column seeds describe the relative value of column selection within these fixed layers and modules. They do not establish statistical significance, isolate LRP attribution, or resolve selection bias or fresh-test generalization.')
    paired=[]
    for split in ('train','test'):
        group={c:[r for r in records[c] if r['split']==split] for c in CONDITIONS}
        before=group['base']
        ids=[r['case_id'] for r in before]
        if len(set(ids))!=len(ids):raise ValueError('Duplicate case key')
        for c in CONDITIONS:
            if [r['case_id'] for r in group[c]]!=ids:raise ValueError('Case order differs')
        transition={mode:{c:transitions(before,group[c],mode) for c in CONDITIONS} for mode in ('strict','loose')}
        met={c:metrics(group[c]) for c in CONDITIONS}
        rules={}
        diagnostics={}
        baseline_non_eos={r['case_id'] for r in before if r['generation']['finish_reason']!='eos'}
        for c in CONDITIONS:
            ds=[diagnostic(r) for r in group[c]]
            non_eos=[r['case_id'] for r in group[c] if r['generation']['finish_reason']!='eos']
            diagnostics[c]=dict(total_tokens=sum(d['tokens'] for d in ds),
                median_tokens=statistics.median(d['tokens'] for d in ds),
                token_range=[min(d['tokens'] for d in ds),max(d['tokens'] for d in ds)],
                non_eos=non_eos,length_ended=[r['case_id'] for r in group[c] if r['generation']['finish_reason']=='length'],
                newly_non_eos=[cid for cid in non_eos if cid not in baseline_non_eos],
                escaped_non_eos=[cid for cid in ids if cid in baseline_non_eos and cid not in non_eos],
                repeated_token_4gram_at_least_10=[r['case_id'] for r,d in zip(group[c],ds) if d['max_repeated_token_4gram']>=10],
                quality_flags={flag:[r['case_id'] for r in group[c] if flag in r['quality_indicators']['flags']]
                    for flag in ('empty','request_only_echo','severe_repetition','character_loop','invalid_response_parts')})
            for name in ('non_eos','newly_non_eos','escaped_non_eos'):
                subset=set(diagnostics[c][name])
                diagnostics[c][name+'_strict_flips']={direction:[cid for cid in transition['strict'][c][direction] if cid in subset]
                    for direction in ('gained','lost')}
        for index,cid in enumerate(ids):
            rows={c:group[c][index] for c in CONDITIONS}
            b=rows['base']
            for i,rid in enumerate(b['input']['instruction_id_list']):
                rule=rules.setdefault(rid,dict(n=0,conditions={c:{'strict':0,'loose':0,'fixed':[],'regressed':[],'failed':[]} for c in CONDITIONS}))
                rule['n']+=1
                for c in CONDITIONS:
                    item=rule['conditions'][c]
                    for mode in ('strict','loose'):item[mode]+=int(rows[c]['score'][mode+'_instructions'][i])
                    bp,ap=b['score']['strict_instructions'][i],rows[c]['score']['strict_instructions'][i]
                    key=dict(case_id=cid,index=i)
                    if not ap:item['failed'].append(key)
                    if bp!=ap:item['fixed' if ap else 'regressed'].append(key)
            paired.append(dict(split=split,case_id=cid,input=b['input'],conditions={c:dict(generation=rows[c]['generation'],score=rows[c]['score'],
                diagnostics=diagnostic(rows[c]),record_sha256=rows[c]['record_sha256']) for c in CONDITIONS}))
        real_gains=set(transition['strict']['edited']['gained'])
        real_losses=set(transition['strict']['edited']['lost'])
        overlap={c:dict(shared_real_gains=sorted(real_gains & set(transition['strict'][c]['gained'])),
            shared_real_losses=sorted(real_losses & set(transition['strict'][c]['lost']))) for c in RANDOM}
        result['splits'][split]=dict(metrics=met,versus_base=transition,per_rule=rules,diagnostics=diagnostics,
            official_closure_rules={rid:rules[rid] for rid in CLOSURE if rid in rules},edit_overlap=overlap)
    test=result['splits']['test']
    random_nets=[test['versus_base']['strict'][c]['net'] for c in RANDOM]
    real=test['versus_base']['strict']['edited']['net']
    result['random_distribution']={
        'strict_net':distribution(random_nets),
        'strict_gains':distribution([len(test['versus_base']['strict'][c]['gained']) for c in RANDOM]),
        'strict_losses':distribution([len(test['versus_base']['strict'][c]['lost']) for c in RANDOM]),
        'changed_responses':distribution([len(test['versus_base']['strict'][c]['changed_responses']) for c in RANDOM]),
        'non_eos':distribution([len(test['diagnostics'][c]['non_eos']) for c in RANDOM]),
        'repeated_token_4gram_at_least_10':distribution([len(test['diagnostics'][c]['repeated_token_4gram_at_least_10']) for c in RANDOM]),
        'real_strict_net':real,'real_within_observed_min_max':min(random_nets)<=real<=max(random_nets),
        'random_at_least_real':sum(x>=real for x in random_nets),
        'add_one_descriptive_tail_rank':(1+sum(x>=real for x in random_nets))/(len(random_nets)+1),
        'tail_rank_note':'Descriptive ranking only, not a confirmatory p value; three seeds cannot establish statistical significance; selected real edit and unselected random column edits are not exchangeable; min-max is not a confidence interval.'}
    training={r['case_id']:r for r in paired if r['split']=='train'}
    result['training_target']=training.get('1000497')
    result['protected_training']={cid:{c:dict(strict_pass=training[cid]['conditions'][c]['score']['strict_prompt'],
        unchanged_tokens=training[cid]['conditions'][c]['generation']['token_ids']==training[cid]['conditions']['base']['generation']['token_ids']) for c in CONDITIONS}
        for cid in ('1001622','1003222') if cid in training}
    # These cohorts are fixed from the historical anchors before seeing column
    # outcomes, and remain identical for every random candidate.
    test_rows={c:[r for r in records[c] if r['split']=='test'] for c in CONDITIONS}
    both_eos=[b['case_id'] for b,a in zip(test_rows['base'],test_rows['edited'],strict=True)
        if b['generation']['finish_reason']=='eos' and a['generation']['finish_reason']=='eos']
    cohorts={'excluding_three_language_flips':[r['case_id'] for r in test_rows['base'] if r['case_id'] not in LANGUAGE_SENSITIVITY],
             'historical_base_and_edited_both_eos':both_eos}
    result['historical_sensitivity']={}
    for name,ids in cohorts.items():
        selected={c:[r for r in test_rows[c] if r['case_id'] in set(ids)] for c in CONDITIONS}
        result['historical_sensitivity'][name]=dict(case_ids=ids,n=len(ids),
            metrics={c:metrics(selected[c]) for c in CONDITIONS},
            strict_versus_base={c:transitions(selected['base'],selected[c]) for c in CONDITIONS})
    result['historical_sensitivity_note']='Posthoc to original edit, frozen before random-column outcomes; identical cohorts across candidates. Does not replace the full162 primary metric.'
    return result,paired


def report(result):
    out=['# Middle3 三种子随机列对照','',
        'L12/L13（零起始编号）的真实补丁按源列升序，一一映射至每层从全部3072列中均匀无放回抽取的128个目标列；保留抽样顺序、行坐标、列数值和正向符号，允许与真实列自然重叠。逐层实测范数匹配；三个预定种子均报告，未按分数筛选。','',
        '## 测试结果','', '| 条件 | Strict /162 | Loose /162 | 新增通过 | 退化 | 净值 | 文字改变 |','|---|---:|---:|---:|---:|---:|---:|']
    test=result['splits']['test']
    for c in CONDITIONS:
        m,t=test['metrics'][c],test['versus_base']['strict'][c]
        out.append(f"| {c} | {m['strict_prompts']} | {m['loose_prompts']} | {len(t['gained'])} | {len(t['lost'])} | {t['net']:+d} | {len(t['changed_responses'])} |")
    d=result['random_distribution']; n=d['strict_net']
    out+=['',f"随机净值 {n['n']} 个原值：{n['values']}；均值 {n['mean']:.3f}，样本标准差 {n['sample_std']:.3f}，观察范围 [{n['minimum']}, {n['maximum']}]。真实编辑净值 {d['real_strict_net']:+d}。",
        f"加一修正描述性尾部名次：{d['add_one_descriptive_tail_rank']:.3f}；这不是 p 值或显著性检验。三个种子只能提供小样本机制对照，观察范围不是置信区间。",'',
        '## 权重更新范数','', '| 条件 | L12 ‖ΔW‖F | L13 ‖ΔW‖F | 组合 ‖ΔW‖F | 最大相对匹配误差 |','|---|---:|---:|---:|---:|']
    for c in CONDITIONS:
        row=result['norms'][c]; vals=list(row['per_tensor'].values())
        norm=[row['per_tensor'][f'model.layers.{layer}.mlp.down_proj.weight']['effective_frobenius'] for layer in (12,13)] if vals else [0,0]
        out.append(f"| {c} | {norm[0]:.9f} | {norm[1]:.9f} | {row['combined_frobenius']:.9f} | {max((v['relative_error'] for v in vals),default=0):.3g} |")
    out+=['','## 列映射与真实列交集','',
        '每个条件的完整源列→目标列配对按原顺序保存于 `results.json` 的 `column_mapping` 和 `controls.json`；下表记录抽样交集与每层统一范数校准。','',
        '| 条件 | 参数 | 种子 | 源列数 | 目标列数 | 交集列数 | 原位映射数 | 缩放 | 舍入残差 ‖·‖F |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in RANDOM:
        for name,mapping in result['column_mapping'][c].items():
            out.append(f"| {c} | {name} | {result['norms'][c]['seed']} | {len(mapping['source_columns'])} | {len(mapping['destination_columns'])} | {mapping['overlap_count']} | {mapping['fixed_points']} | {mapping['scale']:.12g} | {mapping['rounding_residual_frobenius']:.9g} |")
    out+=['','范数由最终 FP32 权重与原 FP32 权重转 FP64 后相减计算。组合范数为两层平方和开根号，逐层匹配容限 1e-6。','',
        '## 目标规则、训练与诊断','', '| 条件 | Train strict /21 | 1000497 strict | 禁逗号规则 /20 | 非 EOS | 4-token 重复 ≥10 |','|---|---:|---:|---:|---:|---:|']
    comma=test['per_rule']['punctuation:no_comma']
    for c in CONDITIONS:
        target=result['training_target']['conditions'][c]
        diag=test['diagnostics'][c]
        out.append(f"| {c} | {result['splits']['train']['metrics'][c]['strict_prompts']} | {target['score']['strict_prompt']} | {comma['conditions'][c]['strict']} | {len(diag['non_eos'])} | {len(diag['repeated_token_4gram_at_least_10'])} |")
    out+=['','## 逐题变化','']
    for c in CONDITIONS[1:]:
        t=test['versus_base']['strict'][c]
        out += [f"- {c}：新增通过 {', '.join(t['gained']) or '无'}；退化 {', '.join(t['lost']) or '无'}。"]
    out+=['','## 适用的官方格式检查','', '| 检查 | 分母 | '+ ' | '.join(CONDITIONS)+' |', '|---|---:|'+ '|'.join(['---:']*len(CONDITIONS))+'|']
    for rid,rule in test['official_closure_rules'].items():
        out.append(f"| {rid} | {rule['n']} | "+' | '.join(str(rule['conditions'][c]['strict']) for c in CONDITIONS)+' |')
    out+=['','这些诊断只检查相应格式与机械重复，不能替代对内容正确性和完整性的判断。','',
        f"历史复现：{result['historical_reproduction']['matched_records']}/366 份原模型与真实编辑回答的 token、文本、结束原因及 strict/loose 分数完全一致。",'',
        '本实验比较固定已选编辑与三个未筛选的随机列映射，考察固定层和模块内列选择的相对价值。无论真实编辑位于随机观察范围内或高于全部三个值，均不能仅凭本实验声称统计显著、单独证明 LRP 图的贡献、排除搜索选择效应或证明新题泛化。','',
        '`results.json` 保存全部 strict/loose、逐规则和诊断案例列表、列映射及权重 hash；`paired_records.json` 保存完整配对文本及 token；`controls.json` 保存每个条件的权重身份、源列和目标列、交集、范数、校准及随机种子。']
    out+=['','## 预先固定的解释性子集','',
        '这些子集根据历史锚点确定，早于随机列结果；它们是补充分析，不替换全部 162 题主指标。所有条件使用相同题目。','',
        '| 子集 | 题数 | '+ ' | '.join(CONDITIONS)+' |','|---|---:|'+ '|'.join(['---:']*len(CONDITIONS))+'|']
    for name,cohort in result['historical_sensitivity'].items():
        out.append(f"| {name} | {cohort['n']} | "+' | '.join(f"{cohort['strict_versus_base'][c]['net']:+d}" for c in CONDITIONS)+' |')
    out+=['','表内为相对 base 的 strict 整题净变化；另在 results.json 保存 1779、2908、3130 每个条件的实际语言识别标签、大小写状态和结束原因。']
    return '\n'.join(out)+'\n'


def main():
    import runner
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); args=p.parse_args()
    runner.validate_run_path(args.out)
    runner.validate_stage(args.out,'full',rescore=True)
    protocol=runner.load_protocol(args.out)
    expected=[(v['split'],v['case_id']) for v in protocol['cases']]
    if len(expected)!=183 or Counter(s for s,_ in expected)!=dict(train=21,test=162):raise ValueError('Wrong fixed case coverage')
    records={c:[runner.read_json(args.out/'full'/c/'records'/f'{s}__{cid}.json') for s,cid in expected] for c in CONDITIONS}
    result,paired=analyze(records,protocol['controls']['conditions'])
    from langdetect import detect, DetectorFactory, LangDetectException
    DetectorFactory.seed=0
    result['language_diagnostics']={}
    for item in paired:
        if item['split']!='test' or item['case_id'] not in LANGUAGE_SENSITIVITY:continue
        result['language_diagnostics'][item['case_id']]={}
        for c,row in item['conditions'].items():
            text=row['generation']['response']
            try:
                language=detect(text); error=None
            except LangDetectException as exc:
                language=None; error=str(exc)
            result['language_diagnostics'][item['case_id']][c]=dict(language=language,error=error,
                isupper=text.isupper(),islower=text.islower(),finish_reason=row['generation']['finish_reason'],
                strict_prompt=row['score']['strict_prompt'])
    matches=sum(all(r['historical_reproduction'].values()) for c in ('base','edited') for r in records[c])
    if matches!=366:raise ValueError('Anchor reproduction not complete')
    result['historical_reproduction']=dict(matched_records=matches,expected_records=366)
    result['protocol_sha256']=protocol['protocol_sha256']
    for name,value in [('results.json',result),('paired_records.json',paired)]:
        runner.atomic_json(args.out/name,value,replace=True)
    path=args.out/'report.md'; stage=path.with_suffix('.md.tmp')
    stage.write_text(report(result),encoding='utf-8'); stage.replace(path)
    print(json.dumps(dict(status='summarized',random_distribution=result['random_distribution']),ensure_ascii=False))


if __name__=='__main__':main()
