import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_saved_predictions import matched_timer, metrics, calibrate

class AuditTests(unittest.TestCase):
    def test_exact_rate(self):
        self.assertAlmostEqual(matched_timer([.5,1,2,3],2),1)
    def test_ties_fractional(self):
        # Threshold 0.2 interrupts 4; threshold 1 interrupts 2. Half at each.
        self.assertAlmostEqual(matched_timer([1,1,2,3],3),.6)
    def test_zero_interruptions(self):
        self.assertEqual(matched_timer([.5,1,2],0),2)
    def test_policy_metrics(self):
        m=metrics(np.array([True,True,False,False]),np.array([1,2,np.nan,np.nan]),
                  np.array([.1,.2,.8,.9]),np.array([1,1,.4,.6]))
        self.assertEqual(m["interruptions"],1)
        self.assertEqual(m["saved_ms"],500)
        self.assertEqual(m["auroc"],1)
    def test_calibration(self):
        self.assertAlmostEqual(calibrate(np.array([0,1]),np.array([0.,1.]))["ece"],0)
if __name__=="__main__": unittest.main()
