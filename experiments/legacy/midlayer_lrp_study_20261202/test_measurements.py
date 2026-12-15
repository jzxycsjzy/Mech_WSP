import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

path=Path(__file__).parent/'code/src/lrp_editing/evolution/lrp_measurements.py'
spec=importlib.util.spec_from_file_location('measurement_subject',path)
subject=importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)

class MeasurementTests(unittest.TestCase):
    def test_measurement_identity_stable_but_scope_specific(self):
        rows=[{'case_id':'a','generation':{'token_ids':[1]}}]
        one=subject.measured_records('/run1','parent',rows)
        self.assertNotIn('attribution_measurement_id',rows[0])
        self.assertEqual(one,subject.measured_records('/run1','parent',rows))
        self.assertNotEqual(one,subject.measured_records('/run2','parent',rows))
        self.assertNotEqual(one,subject.measured_records('/run1','other',rows))

    def test_all_passing_cases_are_measured_before_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'graph.json';path.write_text('{}')
            records=[{'case_id':str(i),'generation':{'token_ids':[i]},'score':{'strict_prompt':True}} for i in range(3)]
            calls=[];writes=[]
            def attr(candidate,rows):
                calls.extend(rows)
                return [NS(case_id=r['case_id'],status='provided',graph_file=str(path),graph_sha256=subject.file_sha(path)) for r in rows]
            host=NS(settings=NS(online_attribution={'all_cases':True}),read_artifact=lambda i:records[i],attributions=attr,
                store=NS(write_json=lambda *a,**kw:writes.append((a,kw))))
            context=NS(split='train',purpose='train_before',iteration=0,operation_id='batch0')
            subject.attribute_training_batch(host,'candidate',[NS(output=i) for i in range(3)],context)
            self.assertEqual(len(calls),3); self.assertEqual(len(writes[0][0][1]['cases']),3)
            context.split='test'
            subject.attribute_training_batch(host,'candidate',[NS(output=0)],context)
            self.assertEqual(len(calls),3)

    def test_missing_graph_blocks_batch(self):
        host=NS(settings=NS(online_attribution={'all_cases':True}),read_artifact=lambda _: {'case_id':'a','generation':{'token_ids':[1]}},
            attributions=lambda *args:[NS(case_id='a',status='not_required',graph_file=None,graph_sha256=None)])
        context=NS(split='train',purpose='train_before',iteration=0,operation_id='batch0')
        with self.assertRaises(ValueError):
            subject.attribute_training_batch(host,'candidate',[NS(output=0)],context)

if __name__=='__main__':unittest.main()
