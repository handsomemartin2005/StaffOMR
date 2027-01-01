"""Offline unit tests. All events here are artificial."""
import unittest
from qa import rule, events_in_bar, unique
from prepare import classify, normalize
from layout import choose
from plan_a_inputs import measure_bounds
from fractions import Fraction as F
class Check(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(classify(2,'In measure 3, what is the lowest pitch?'),(3,'pitch'))
        self.assertIsNone(classify(2,'In measures 3–4, what is the highest pitch?'))
        self.assertIsNone(classify(1,'In measure 3, what is the lowest pitch?'))
        self.assertEqual(classify(2,'In measure 36, which note has the longest duration?'),(36,'joint'))
    def test_values(self):
        self.assertEqual(normalize('C4','pitch'),'60')
        self.assertEqual(normalize('F♭6','pitch'),'88')
        self.assertIsNone(normalize('E♭','pitch'))
        self.assertIsNone(normalize('A2;A3','note'))
        self.assertEqual(normalize('Dotted eighth rest','rest'),'3/4')
        self.assertEqual(normalize('Thirty-second note','note'),'1/8')
    def test_windows(self):
        layout=dict(staves=2,staff_x=[[10,20],[20,30]],system_x=[40,60])
        ev=[dict(x=x,pitch=60+i,duration='1/2',staff=1+i%2) for i,x in enumerate([10,19,20,29,45])]
        self.assertEqual(events_in_bar(layout,ev,'staff'),[(60,F(1,2)),(63,F(1,2))])
        self.assertEqual(events_in_bar(layout,ev,'system'),[(64,F(1,2))])
    def test_measure_bounds_use_the_rendered_anchor_bar(self):
        region=dict(start=5,offset=1,x=[10,30,50,90])
        layout=dict(system_x=[40,80])
        self.assertEqual(measure_bounds(region,layout,6),(40,80))
        self.assertEqual(measure_bounds(region,layout,7),(80,160))
    def test_rule(self):
        e=[(60,F(1,2)),('R',F(1,4)),(67,F(2)),(50,F(0))]
        self.assertEqual(rule('highest pitch?',e),'67')
        self.assertEqual(rule('shortest note value?',e),'1/2')
        self.assertEqual(rule('longest rest value?',e),'1/4')
        self.assertEqual(rule('lowest pitch?',[]),'NA')
        self.assertEqual(rule('highest pitch?',[(60,F(2)),(67,F(1,2))]),rule('highest pitch?',[(60,F(1,2)),(67,F(2))]))
    def test_offsets(self):
        ss=[dict(printed=None,x=[0,10,20,30],same=True),dict(printed=3,x=[0,10,20],same=True)]
        self.assertEqual(choose(ss,1)['offset'],1)
        self.assertEqual(choose(ss,4)['offset'],1)
        self.assertIsNone(choose(ss,10))
        self.assertRaises(ValueError,unique,[dict(id=1),dict(id=1)],'id')


if __name__ == "__main__":
    unittest.main()
