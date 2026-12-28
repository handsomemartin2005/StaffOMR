"""CPU regression checks. No images, private training labels or weights needed."""
from collections import Counter
from fractions import Fraction
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from eventnet_predict_repaired import config
from eventnet_rest_eval import rest_counts
from eventnet_source_rest_fit import augment
from eventnet_rest_fit import vector

portable=Path(__file__).resolve().parents[1]/"acl_release/results/eventnet_improvement/recount_rests.py"
spec=importlib.util.spec_from_file_location("recount_rests",portable)
rr=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


class RestRepairTests(unittest.TestCase):
    def setUp(self):
        self.im=np.zeros((128,256),dtype=np.uint8)
        self.old=np.array([[4,64,0,3,0,0,2,41,0,0]],dtype=np.float32)
        self.entries=[("s",0,self.im,self.old),("s",1,self.im,self.old)]
        self.add=[1,20,54,1,4,-1,0,-1,-1,99,0]

    def test_only_selected_staff_changes_and_input_is_untouched(self):
        out=augment(self.entries,{"s":[self.add],"unused":[]})
        self.assertEqual([e[:2] for e in out],[("s",0),("s",1)])
        self.assertTrue(all(e[2] is self.im for e in out))
        self.assertEqual(len(self.old),1)
        np.testing.assert_array_equal(out[0][3],self.old)
        np.testing.assert_array_equal(out[1][3][:1],self.old)
        np.testing.assert_array_equal(out[1][3][-1],self.add[1:])

    def test_rejects_new_staff_pitch_label_and_bounds(self):
        for k,value in ((0,2),(7,1),(8,41),(9,0),(10,1),(1,256),(2,127),(3,0)):
            r=self.add.copy()
            r[k]=value
            with self.subTest(field=k), self.assertRaises(AssertionError):
                augment(self.entries,{"s":[r]})

    def test_line_suppression(self):
        self.im[64,0:256]=255
        self.assertEqual(float(vector(self.im,128,64,4).sum()),0)
        self.im[62:68,127:129]=255
        self.assertAlmostEqual(float(np.linalg.norm(vector(self.im,128,64,4))),1,places=5)
        self.assertTrue(np.isfinite(vector(self.im,0,2,4)).all())

    def test_rest_multiplicity_and_thirds(self):
        gold=Counter({("R",Fraction(1,2)):2,("R",Fraction(1,3)):1})
        events=[[1,"R","1/2"]]*3+[[1,"R","2/6"]]
        self.assertEqual(rest_counts(events,gold),
                         dict(reference_rest=3,predicted_rest=4,matches_rest=3,
                              gold_third=1,pred_third=1,hits_third=1))

    def test_supported_endpoints(self):
        self.assertEqual(config(0,"dual",4,packed=True),"source")
        self.assertEqual(config(5,"dual",1,joint=True),"joint5")
        self.assertEqual(config(5,"swap",4),"mixed5")
        self.assertEqual(config(5,"shared",1,target_only=True),"target5")
        self.assertEqual(config(50,"grammar_modern",4,rhythm=True),"target50")

    def test_reject_unmeasured_controls(self):
        for args in (dict(pages=0,arm="dual",views=4,joint=True),dict(pages=5,arm="swap",views=1,joint=True),
                     dict(pages=50,arm="dual",views=1),dict(pages=0,arm="dual",views=4,rhythm=True),
                     dict(pages=5,arm="grammar_modern",views=1,target_only=True),dict(pages=0,arm="swap",views=4),
                     dict(pages=5,arm="shared",views=1,packed=True),dict(pages=5,arm="dual",views=4,target_only=True)):
            with self.assertRaises(ValueError):
                config(**args)

    def test_portable_recount_rejects_inconsistent_note_and_rest_totals(self):
        row=dict(inputs=1,reference=7,tokens=30,predicted=6,matches=5,duration_matches=5,pitch_matches=6,
                 reference_rest=3,predicted_rest=2,matches_rest=2)
        ref=["main","w001",1,7,30]
        rr.verify_page(row,ref)
        for key,value in (("reference",8),("matches_rest",0),("matches_rest",3),("predicted_rest",-1),
                          ("reference_rest",8),("inputs",1.0)):
            with self.assertRaises(ValueError):
                rr.verify_page({**row,key:value},ref)


if __name__=="__main__":
    unittest.main()
