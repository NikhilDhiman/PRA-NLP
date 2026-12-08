import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/local/followup50'))
from vote_core import vote
class VoteTest(unittest.TestCase):
 def test_abstain_majority_and_ties(self):
  self.assertEqual(vote([None,None,None]),(None,{},False,0))
  self.assertEqual(vote(['B',None,'B']),('B',{'B':2},False,2))
  self.assertEqual(vote([None,'C','A']),('C',{'C':1,'A':1},True,1))
  self.assertEqual(vote(['D','A','C']),('D',{'D':1,'A':1,'C':1},True,1))
  with self.assertRaises(ValueError):vote(['E',None,None])
