"""Checks synthetic label grounding and forgetting-aware bank transitions."""
import copy, unittest
from skill_library.qer_retention import validate_proposal,select_bank,FAMILIES

def proposal():
 return {'tools':[{'name':'StoreRecord','description':'archive the record','parameters':{'record_id':{'type':'string','required':True},'mode':{'type':'string','required':True},'notify':{'type':'boolean','required':False}}},{'name':'DeleteRecord','description':'delete the record','parameters':{'record_id':{'type':'string','required':True},'force':{'type':'boolean','required':False}}}], 'request':{'operation':'archive the record','inputs':{'mode':'false'},'bindings':{'record_id':'active_id'}},'observation':{'active_id':'RID-A','inactive_id':'RID-B'},'answer':{'name':'StoreRecord','parameters':{'record_id':'RID-A','mode':'false'}}}

class Checks(unittest.TestCase):
 def test_reject_wrong_reference_and_type(self):
  p=proposal();r=validate_proposal(p,'reference_grounding')
  self.assertNotIn(r['answer'],r['user']);self.assertNotIn('StoreRecord',r['user'])
  for param,value in [('record_id','RID-B'),('mode',False)]:
   bad=copy.deepcopy(p);bad['answer']['parameters'][param]=value
   with self.assertRaises(ValueError): validate_proposal(bad,'reference_grounding')
 def test_reject_undeclared_optional_and_wrong_operation(self):
  for mutation in ('optional','operation'):
   bad=proposal()
   if mutation=='optional':bad['answer']['parameters']['notify']=True
   else:bad['request']['operation']='something else'
   with self.assertRaises(ValueError): validate_proposal(bad,'protocol_compliance')
 def test_each_family_and_no_silent_fallback(self):
  for family in FAMILIES: validate_proposal(proposal(),family)
  with self.assertRaises(RuntimeError): select_bank([],256,1,[])
 def test_keeps_forgotten_old_but_rejects_unknown_new(self):
  evidence=[];previous=[]
  for family in FAMILIES:
   for i in range(12):
    p=proposal();p['request']['inputs']['mode']=str(i);p['answer']['parameters']['mode']=str(i)
    r=validate_proposal(p,'reference_grounding');r['capability']=family;r['user']+=family
    old=i<8
    if old: previous.append(r)
    evidence.append({'record':r,'known':i!=0 and i!=11,'solver_model':'parent'})
  bank=select_bank(evidence,24,2,previous)
  self.assertEqual(len(bank),24)
  self.assertEqual(sum(not r['retention_current_correct'] for r in bank),3)
  self.assertFalse(any(r['qer_proposal']['request']['inputs']['mode']=='11' for r in bank))
  self.assertEqual(sum(r['retention_first_round']==2 for r in bank),24)

if __name__=='__main__':unittest.main()
