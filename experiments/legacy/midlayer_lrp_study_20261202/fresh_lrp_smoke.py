"""Isolated CPU acceptance check; never executes or changes a formal experiment arm."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import study


def main():
    import torch
    from lrp_editing.evolution.runtime import EditingHost,generation_record
    from lrp_editing.evolution.edited_attribution import EditedAttribution
    assert Path.cwd().resolve()==Path(study.REMOTE_ROOT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    started=time.monotonic()
    conf=study.settings_for('all')
    conf=replace(conf,editing=replace(conf.editing,model=replace(conf.editing.model,device='cpu')),
                 online_attribution={**conf.online_attribution,'device':'cpu'})
    run=study.HERE/'preflight/cpu_live_lrp'
    frozen=study.load_frozen()
    host=EditingHost(conf,frozen,run)
    assert host.weights.base_fingerprint==study.EXPECTED_BASE
    cases=host.dataset.select(frozen['batches'][0]['ids'])
    rows=[generation_record(host.backend,host.evaluator,case) for case in cases]
    print(json.dumps({'stage':'generated','cases':[(r['case_id'],r['score']['strict_prompt']) for r in rows]}),flush=True)
    assert any(r['score']['strict_prompt'] for r in rows) and any(not r['score']['strict_prompt'] for r in rows)
    anchors=host.attributions(host.seed_id,rows)
    assert len(anchors)==3 and all(a.status=='provided' and a.graph_file for a in anchors)
    print(json.dumps({'stage':'parent_attributed','cases':len(anchors)}),flush=True)
    edited=EditedAttribution(host._online_attribution,host.weights,host.seed_id,anchors)
    name=next(n for n in host.weights.parameters if n.endswith('layers.12.mlp.down_proj.weight'))
    host.weights.edit_weight(name,'add',0.00001,'CPU smoke only: verify changed-weight attribution',selection=[[0,1],[0,1]])
    host.backend.reload_weights(host.weights.revision)
    changed=host.space.capture()
    changed_rows=[generation_record(host.backend,host.evaluator,case) for case in cases]
    measurements,files=edited.refresh(changed_rows)
    edited.require_measured(changed)
    assert len(measurements)==len(files)==3
    assert all(v['mode']=='fresh_current_output_and_matched_parent_objective' for v in measurements.values())
    study.write(study.HERE/'preflight/cpu_live_lrp_success.json',dict(
        success=True,device='cpu',parent_cases=3,changed_weight_cases=3,
        matched_and_fresh_graphs_verified=True,localizer='copilot_sdk:gpt-6-astra:xhigh',
        base_fingerprint=host.weights.base_fingerprint,seconds=time.monotonic()-started,
        completed_at=datetime.now(timezone.utc).isoformat()))
    print(json.dumps({'stage':'success','seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':main()
