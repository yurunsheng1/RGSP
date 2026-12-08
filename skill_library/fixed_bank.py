"""Freeze initial Q1 anchors and verify byte-identical targets at every round."""
from pathlib import Path
from collections import Counter
import argparse,json,os,shutil
from types import SimpleNamespace
import full_run_audit as a
from skill_library.qer_retention import check,validate_proposal,digest
from skill_library.retention import _record_key
from tool_call.grading import parse_tool_calls

def materialize(bank,output,plastic,round_index):
 bank=Path(bank);output=Path(output);root=a.R;receipt=root/'banks/FIXED_BANK_ACCEPTANCE.json'
 rows=a.read(bank);assert len(rows)==256
 evidence_path=Path(str(bank)+'.parent_probe.json');evidence={_record_key(e['record']):e for e in a.read(evidence_path)}
 qer=os.environ.get('SKILL_SP_FIXED_BANK_QER_MODEL', str(root/'Skill-SP/models/qwen3-4b-ins_questioner_v1/global_step_5/actor/huggingface'))
 for r in rows:
  assert r['qer_model']==qer and r['qer_round']==1
  assert r['retention_solver_model']==a.BASE
  v=validate_proposal(r['qer_proposal'],r['capability']);assert all(v[k]==r[k] for k in ('system','user','answer'))
  e=evidence[_record_key(r)];calls=parse_tool_calls(e['response'])
  assert e['solver_model']==a.BASE and e['known'] and len(calls)==1
  assert digest(calls[0])==digest(json.loads(r['answer']))
 check(SimpleNamespace(input=str(bank),size=256,api_bank=a.API_BANK,plastic_pool=str(plastic)))
 h=a.sha(bank);eh=a.sha(evidence_path)
 if receipt.exists():
  prior=a.read(receipt);assert h==prior['bank_sha256'],'fixed bank mutated';assert eh==prior['parent_probe_sha256'],'parent evidence mutated'
 else:
  assert round_index==1
  a.write(receipt,dict(capacity=256,bank=str(bank),bank_sha256=h,parent_probe=str(evidence_path),parent_probe_sha256=eh,parent_solver=a.BASE,qer=qer,raw_parent_scores_replayed=True,targets_frozen=True,refresh=False,family_counts=dict(Counter(x['capability'] for x in rows)),utc=a.now()))
  protocol=a.read(root/'PROTOCOL.json');protocol['fixed_bank_sha256']=h;a.write(root/'PROTOCOL.json',protocol)
 if output.exists():assert a.sha(output)==h,'stage fixed bank mutated'
 else:shutil.copy2(bank,output)
 for suffix in ['.parent_probe.json','.candidates.json']:
  src=Path(str(bank)+suffix)
  if src.exists():shutil.copy2(src,Path(str(output)+suffix))
 report=dict(mode='fixed_initial_bank',size=256,bank_sha256=h,source=str(bank),round=round_index,newly_admitted=(256 if round_index==1 else 0),bank_refresh_performed=False,parent_probe_performed_this_round=(round_index==1),fixed_targets_never_refreshed=True,utc=a.now())
 a.write(str(output)+'.report.json',report);a.write(str(output).replace('_retention.json','_retention_report.json'),report)
 a.write(root/f'audit/round{round_index}/FIXED_BANK_ACCEPTANCE.json',report)
 print('FIXED_BANK_ACCEPTED',round_index,h,flush=True)
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bank',required=True);p.add_argument('--output',required=True);p.add_argument('--plastic',required=True);p.add_argument('--round',type=int,required=True);x=p.parse_args();materialize(x.bank,x.output,x.plastic,x.round)
