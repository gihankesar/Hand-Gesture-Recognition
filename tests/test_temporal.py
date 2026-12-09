import unittest
from gesture.temporal import TemporalClassifier

class TemporalTests(unittest.TestCase):
    def test_rotation(self):
        m=TemporalClassifier()
        for t in range(0,501,50): m.update(t,.6,15,70,1.4)
        for t in range(550,1001,50): m.update(t,-.3,80,70,1.4)
        self.assertEqual(m.classify(),'Open Palm')
    def test_change(self):
        m=TemporalClassifier()
        for t in range(0,501,50): m.update(t,.6,80,70,1.4)
        for t in range(550,1001,50): m.update(t,-.7,80,40,1.1)
        self.assertEqual(m.classify(),'Four Fingers')
    def test_reset(self):
        m=TemporalClassifier(); m.update(0,.6,15,70,1.4)
        self.assertIsNone(m.update(50,None,None,None,None))
        self.assertEqual(m.classify(),'Unknown')
        self.assertEqual(m.update(100,-.7,80,40,1.1),-.7)
    def test_persistent_error(self):
        m=TemporalClassifier(); m.update(0,.6,80,70,1.4)
        for t in range(50,5001,50): m.update(t,-.4,80,70,1.4)
        self.assertEqual(m.classify(),'Four Fingers')
