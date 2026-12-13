import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from acl_report import bootstrap,EXT,SEEDS,GS,OL,M
class TestEstimates(unittest.TestCase):
    def test_work_paired_delta(self):
        def data(offset):
            return {s: {f'samples/{k}/p1':dict(reference=100,predicted=100,matches=offset+k,event_f1=offset+k) for k in range(10)} for s in SEEDS}
        est=bootstrap(data(10),data(1),EXT,500)
        for name in ('low','high','delta'):self.assertAlmostEqual(est[name],9)
        self.assertEqual(est['clusters'],10);self.assertEqual(est['wins'],10)
    def test_identical_and_micro(self):
        def data(add):
            return {s: {'samples/1/p1':dict(reference=100,predicted=100,matches=add,event_f1=add),
                        'samples/1/p2':dict(reference=1,predicted=1,matches=0,event_f1=0)} for s in SEEDS}
        self.assertAlmostEqual(bootstrap(data(90),data(0),EXT,500)['delta'],9000/101)
        self.assertEqual(bootstrap(data(90),data(90),EXT,500)['delta'],0)
    def test_grandstaff_counts_works_not_ten_independent_works(self):
        v={M['rows'][i]['page']:dict(reference=1,predicted=1,matches=1,event_f1=100) for i in M['tests'][GS]}
        rows={s:v for s in SEEDS};result=bootstrap(rows,rows,GS,500)
        self.assertEqual(result['clusters'],2);self.assertIsNone(result['low'])
    def test_sample_budget_is_matched_same_arm_and_reproducible(self):
        import csv
        out=Path(__file__).resolve().parents[1]/'outputs/acl_transfer'
        def read(name):
            with (out/name).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
        metric=read('metrics.csv');audit=read('budget_efficiency_by_seed.csv');paired=read('paired.csv')
        domain=['OLiMPiC','GrandStaff-LMX','DoReMi','Kozeluh']
        for row in audit:
            if row['arm']!='grammar' or row['lower_source']!='240' or row['higher_source']!='480':continue
            seed=int(row['seed'])
            for field,n in [('lower_macro',240),('higher_macro',480)]:
                vals=[float(next(x['event_f1'] for x in metric if x['dataset']==d and x['arm']=='grammar' and x['stage']=='source' and int(x['source'])==n and int(x['seed'])==seed)) for d in domain]
                self.assertAlmostEqual(float(row[field]),sum(vals)/4,places=9)
            self.assertGreater(float(row['macro_delta']),0)
        rows=[r for r in paired if r['dataset']=='OLiMPiC' and r['n']=='240' and r['arm']=='grammar' and r['stage']=='source' and r['base_n']=='480']
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['base'],'grammar');self.assertEqual(rows[0]['base_stage'],'source')
if __name__=='__main__':unittest.main()
