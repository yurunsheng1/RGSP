"""Preserve scored Qer proposals and supplement a deficient capability only."""
from pathlib import Path
from collections import Counter
import argparse,json,os,subprocess,sys,hashlib
from skill_library.qer_retention import FAMILIES,dump,select_bank
from skill_library.retention import _record_key

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(action,*args):
 subprocess.run([sys.executable,'-m','skill_library.qer_retention',action,*map(str,args)],check=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('qer');p.add_argument('solver');p.add_argument('output');p.add_argument('round',type=int);p.add_argument('size',type=int);p.add_argument('--previous');p.add_argument('--plastic');a=p.parse_args()
 output=Path(a.output);candidates=Path(a.output+'.candidates.json');probe=Path(a.output+'.parent_probe.json');previous=read(a.previous) if a.previous else [];oldkeys={_record_key(r) for r in previous}
 if (os.getenv('SKILL_SP_REUSE_PREPARED_SOLVER_DATA')=='1' or os.getenv('SKILL_SP_CONTINUE_ACQUISITION')=='1') and output.exists() and Path(str(output)+'.report.json').exists():
  bank=read(output);report=read(str(output)+'.report.json')
  assert all(_record_key(r) in oldkeys or (r['qer_model']==a.qer and r['qer_round']==a.round) for r in bank),'prepared retention Qer lineage'
  assert all(r['retention_solver_model']==a.solver for r in bank),'prepared retention Solver lineage'
  run('check','--input',output,'--size',a.size,'--api-bank',os.environ['API_BANK_DATA_DIR'],*(['--plastic-pool',a.plastic] if a.plastic else []))
  if a.plastic and report['plastic_sha256']!=sha(a.plastic):
   report.update(previous_plastic_sha256=report['plastic_sha256'],plastic_sha256=sha(a.plastic),reused_after_verified_plastic_expansion=True);dump(str(output)+'.report.json',report)
  print('REUSE_ACCEPTED_QER_BANK',len(bank),flush=True);return
 extra=[]
 if a.previous:extra+=['--previous',a.previous]
 if a.plastic:extra+=['--plastic-pool',a.plastic]
 can_resume=os.getenv('SKILL_SP_REUSE_PREPARED_SOLVER_DATA')=='1' and candidates.exists() and probe.exists() and Path(str(probe)+'.report.json').exists()
 if can_resume:
  records=read(candidates);evidence=read(probe)
  assert all(r['qer_model']==a.qer and r['qer_round']==a.round for r in records),'saved Qer lineage mismatch'
  assert all(e['solver_model']==a.solver for e in evidence),'saved Solver probe lineage mismatch'
  print('REUSE_SCORED_QER_PROPOSALS',len(records),len(evidence),flush=True)
 else:
  run('propose','--model',a.qer,'--output',candidates,'--count',os.getenv('SKILL_SP_QER_RETENTION_PROPOSALS','768'),'--round',a.round,'--seed',a.round+20)
  run('probe','--model',a.solver,'--input',candidates,'--output',probe,'--api-bank',os.environ['API_BANK_DATA_DIR'],*extra)
  records=read(candidates);evidence=read(probe)
 base_report=read(str(candidates)+'.report.json');initial_generated=base_report['generated'];supplements=[]
 for attempt in range(9):
  bykey={_record_key(e['record']):e for e in evidence};evidence=list(bykey.values())
  eligible=Counter(e['record']['capability'] for e in evidence if e['known'] or _record_key(e['record']) in oldkeys)
  deficits={f:max(0,a.size//3+(i<a.size%3)-eligible[f]) for i,f in enumerate(FAMILIES)}
  if not any(deficits.values()):
   selected=select_bank(evidence,a.size,a.round,previous);assert len(selected)==a.size
   dump(candidates,records);dump(probe,evidence)
   dump(str(probe)+'.report.json',{'scored':len(evidence),'known':sum(e['known'] for e in evidence),'supplemented':bool(supplements),'benchmark_content_shown_to_qer':False})
   run('select','--input',probe,'--output',output,'--round',a.round,'--size',a.size,*(['--previous',a.previous] if a.previous else []))
   report=read(str(output)+'.report.json');report.update(initial_proposals_generated=initial_generated,actual_proposals_generated=initial_generated+sum(x['generated'] for x in supplements),targeted_supplements=supplements,initial_proposal_report=base_report,plastic_sha256=sha(a.plastic) if a.plastic else None,proposal_shortfall_policy='additional fresh Qer generation for deficient family; admission unchanged; no fallback or answer repair');dump(str(output)+'.report.json',report)
   run('check','--input',output,'--size',a.size,'--api-bank',os.environ['API_BANK_DATA_DIR'],*(['--plastic-pool',a.plastic] if a.plastic else []));return
  if attempt==8:raise RuntimeError(f'Qer retention capability deficits after8 supplements: {deficits}')
  family=max(deficits,key=deficits.get);count=max(96,3*deficits[family]);seed=a.round*1000+attempt+101;cp=Path(a.output+f'.supplement_{attempt+1}.candidates.json');pp=Path(a.output+f'.supplement_{attempt+1}.parent_probe.json')
  print('TARGETED_QER_SUPPLEMENT',family,'deficits',deficits,'count',count,flush=True)
  run('propose','--model',a.qer,'--output',cp,'--count',count,'--round',a.round,'--seed',seed,'--family',family)
  run('probe','--model',a.solver,'--input',cp,'--output',pp,'--api-bank',os.environ['API_BANK_DATA_DIR'],*(['--plastic-pool',a.plastic] if a.plastic else []))
  present={_record_key(r) for r in records}
  records.extend(r for r in read(cp) if _record_key(r) not in present)
  evidence.extend(read(pp));rr=read(str(cp)+'.report.json');supplements.append({'family':family,'generated':rr['generated'],'verified':rr['accepted'],'seed':seed,'proposal_file':str(cp),'proposal_sha256':sha(cp),'raw_file':str(cp)+'.raw.json','probe_file':str(pp),'probe_sha256':sha(pp)})
  dump(candidates,records);dump(probe,list({_record_key(e['record']):e for e in evidence}.values()))
if __name__=='__main__':main()
