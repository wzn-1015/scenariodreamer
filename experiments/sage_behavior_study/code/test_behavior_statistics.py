import unittest
import numpy as np
from behavior_statistics import paired_difference, summarize_method, require_complete


class StatisticsTests(unittest.TestCase):
    def test_identical_paired_results_have_zero_interval(self):
        result=paired_difference(np.array([0.,1.,0.,1.]),np.array([0.,1.,0.,1.]),123)
        self.assertEqual(result['difference'],0.)
        self.assertEqual(result['ci95'],[0.,0.])

    def test_ineligible_scene_remains_in_attack_denominator(self):
        metrics=[{'eligible':True,'valid_attack_success':True,'realism_penalty':3.},
                 {'eligible':False,'valid_attack_success':False,'realism_penalty':None}]
        result=summarize_method(metrics)
        self.assertEqual(result['valid_attack_success']['rate'],.5)
        self.assertEqual(result['valid_attack_success']['denominator'],2)
        self.assertEqual(result['realism_penalty']['denominator'],1)

    def test_missing_or_duplicate_cells_cannot_be_reported_as_complete(self):
        expected={('a','reference'),('a','weight_mix')}
        with self.assertRaises(ValueError):require_complete(expected,[('a','reference')])
        with self.assertRaises(ValueError):require_complete(expected,[('a','reference')]*2)
        require_complete(expected,list(expected))


if __name__=='__main__':unittest.main()
