import unittest
import numpy as np
from study_methods import feasibility,repair_candidate,geometric_candidate


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.base={'states':np.array([[0.,0,0,0,1,4,2],[0,8,0,0,1,4,2],[0,18,0,0,1,4,2]]),
                   'classes':np.zeros(3,dtype=int),'lanes':np.array([[[0.,-10],[0,30]]])}
    def test_baseline_is_feasible(self):
        self.assertTrue(feasibility(self.base,self.base,1)['feasible'])
    def test_size_changes_are_not_silently_accepted(self):
        candidate={**self.base,'states':self.base['states'].copy()};candidate['states'][1,5]*=1.2
        result=feasibility(candidate,self.base,1)
        self.assertFalse(result['feasible']);self.assertIn('shape',result['violations'])
    def test_new_overlap_is_rejected(self):
        candidate={**self.base,'states':self.base['states'].copy()};candidate['states'][1,1]=1.
        self.assertIn('collision',feasibility(candidate,self.base,1)['violations'])
    def test_geometric_control_preserves_other_attributes(self):
        candidate=geometric_candidate(self.base,1,np.array([0.,6.]),.5)
        self.assertEqual(candidate['states'][1,1],7.)
        np.testing.assert_array_equal(candidate['states'][:,2:],self.base['states'][:,2:])
        self.assertEqual(self.base['states'][1,1],8.)
    def test_backtracking_returns_feasible_and_reports_reduced_intensity(self):
        candidate=geometric_candidate(self.base,1,np.array([5.,8.]),1.)
        repaired,scale=repair_candidate(candidate,self.base,1)
        self.assertTrue(feasibility(repaired,self.base,1)['feasible'])
        self.assertLess(scale,1.);self.assertGreater(scale,0.)


if __name__=='__main__':unittest.main()
