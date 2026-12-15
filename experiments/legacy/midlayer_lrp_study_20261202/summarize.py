"""Summarize only completed arms; compare exact original token trajectories across arms."""
import json
import math
from collections import defaultdict
from pathlib import Path
from study import ARMS, HERE, write


def load(path):
    return json.loads(Path(path).read_text())


def per_type(before, after):
    groups = defaultdict(lambda:dict(n=0,before=0,after=0,fixed=0,regressed=0))
    for old,new in zip(before,after,strict=True):
        assert old['case_id'] == new['case_id']
        tags=old['input']['instruction_id_list']
        for tag,was,now in zip(tags,old['score']['strict_instructions'],new['score']['strict_instructions'],strict=True):
            row=groups[tag]
            row['n']+=1; row['before']+=int(was); row['after']+=int(now)
            row['fixed']+=int(now and not was); row['regressed']+=int(was and not now)
    return dict(groups)


def main():
    results=[]
    reference=None
    pending=[]
    for arm,layers in ARMS.items():
        root=HERE/'arms'/arm/'pilot'
        if not (root/'completed.json').exists():
            pending.append(arm)
            continue
        done=load(root/'completed.json')
        assert done['lrp_coverage']['complete'] and done['lrp_coverage']['parent_cases']==21
        summary=load(root/'comparison/summary.json')
        before=load(root/'comparison/before.json'); after=load(root/'comparison/after.json')
        assert done['iterations']==7 and summary['complete'] and len(before)==len(after)==162
        baseline=[(r['case_id'],r['generation']['token_ids'],r['score']) for r in before]
        if reference is None:
            reference=baseline
        else:
            assert baseline==reference, 'Original baseline trajectories differ across arms'
        train=load(root/'training_comparison.json')
        train_count={phase:sum(r['score']['strict_prompt'] for r in train[phase]['records'])
                     for phase in ('original','selected')}
        audit=load(root/'weight_audit.json')
        assert audit['out_of_range_changed']==0
        metrics=load(root/'metrics-summary.json')
        result=dict(arm=arm,allowed_layers=layers,
            training=train_count,development=summary['development'],
            test_before=sum(r['score']['strict_prompt'] for r in before),
            test_after=sum(r['score']['strict_prompt'] for r in after),
            fixed=summary['paired']['fixed_case_ids'],regressed=summary['paired']['regressed_case_ids'],
            quality=summary['quality_indicators'],response_changed=summary['response_changed'],
            changed_layers=sorted({r['layer'] for r in audit['changed']}),
            changed_elements=audit['changed_elements'],delta_l2=math.sqrt(sum(r['l2']**2 for r in audit['changed'])),
            accepted_candidates=metrics['accepted_candidate_count'],
            elapsed_seconds=done['elapsed_seconds'],per_instruction_type=per_type(before,after),
            model_usage=metrics.get('model_usage',{}))
        results.append(result)
    if pending:
        raise RuntimeError('Refusing to publish an incomplete five-arm result: ' + ', '.join(pending))
    write(HERE/'summary.json',dict(complete=not pending,pending=pending,results=results,
          baseline_tokens_equal_across_completed_arms=True,
          note='Fixed historical comparison set; one search run per arm; not an independent blind generalization claim.'))
    lines=['# 中间层范围限制：逐 case 在线 LRP 对照结果','',
           '五个独立编辑组，各七个同类三例批次、一个编辑 epoch。开发集选模；162题为已使用过的历史对照集。', '',
           '每批全部训练样本在当前父候选权重上计算 LRP；通过样本使用明确标记的保护性锚点。修改后检查匹配父目标和新输出归因。', '',
           '|组别|实际修改层|训练通过/21|开发通过/14|测试通过/162|新增通过|新增退化|',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        dev=r['development']['after']
        lines.append(f"|{r['arm']}|{r['changed_layers']}|{r['training']['selected']}|{round(dev*14)}|{r['test_after']}|{len(r['fixed'])}|{len(r['regressed'])}|")
    if results:
        first=results[0]
        lines+=['',f"原模型：训练 {first['training']['original']}/21；开发 {round(first['development']['before']*14)}/14；测试 {first['test_before']}/162。"]
    lines+=['','未完成组：'+(', '.join(pending) if pending else '无'),'',
            '完整分类指标、权重改动规模和成本见 summary.json；逐题生成与原始轨迹保存在各组 pilot/comparison。',
            '通过数只代表官方规则检查；内容质量、重复、终止及真实规则修复仍需结合回答与后续轨迹诊断。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'completed':len(results),'pending':pending},ensure_ascii=False))


if __name__=='__main__':
    main()
