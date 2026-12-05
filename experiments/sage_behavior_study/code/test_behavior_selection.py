import unittest
import numpy as np
from behavior_selection import moving_threat_target


class TargetTests(unittest.TestCase):
    def test_parked_nearest_is_not_selected(self):
        a=np.array([[1.,0,0,0],[10,0,-2,0]]);t=np.array([[0,1],[0,1]])
        self.assertEqual(moving_threat_target(a,t,np.zeros(4),np.ones(2,bool),np.zeros(2,bool)),1)
    def test_initially_invalid_is_not_selected(self):
        a=np.array([[1.,0,-1,0],[10,0,-2,0]]);t=np.array([[0,1],[0,1]])
        self.assertEqual(moving_threat_target(a,t,np.zeros(4),np.ones(2,bool),np.array([True,False])),1)
    def test_no_moving_vehicle_is_explicit_none(self):
        self.assertIsNone(moving_threat_target(np.zeros((1,4)),np.array([[0,1]]),np.zeros(4),np.ones(1,bool),np.zeros(1,bool)))
    def test_approaching_vehicle_preferred_to_departing_one(self):
        a=np.array([[10.,0,2,0],[10,0,-2,0]]);t=np.array([[0,1],[0,1]])
        self.assertEqual(moving_threat_target(a,t,np.zeros(4),np.ones(2,bool),np.zeros(2,bool)),1)


if __name__=='__main__':unittest.main()
