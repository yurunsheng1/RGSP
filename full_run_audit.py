"""Receipts for a fresh Qwen Q1-Q5/S1-S5 lineage; no fixed plastic count."""
from pathlib import Path
import argparse,json,hashlib,math,os,shutil
from datetime import datetime,timezone
from collections import Counter
SRC=Path(__file__).resolve().parent
R=Path(os.environ.get('SKILL_SP_OUTPUT_DIR', str(SRC/'outputs/qwen-qer-maintained'))).resolve()
STORAGE=Path(os.environ.get('STORAGE_PATH', str(R/'Skill-SP'))).resolve()
BASE=os.environ.get('QWEN3_4B_MODEL_PATH', '')
API_BANK=os.environ.get('API_BANK_DATA_DIR', str(SRC/'benchmarks/API-Bank'))
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2));q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def phase(value):
 write(R/'DETAIL_PHASE.json',{'phase':value,'utc':now()})
def audit_acquisition(i,name,records):
 """Replay retained plastic labels from fresh parent Solver's ten raw samples."""
 from tool_call.grading import summarize_tool_call_predictions,tool_calls_equal
 from skill_library.retention import _record_key
 needed={(r['data_source'],_record_key(r)):r for r in records}
 assert len(needed)==len(records),(i,'duplicate plastic records')
 matched={};files={};generated=STORAGE/'generated_question'
 for source in ('skill','explore'):
  for path in sorted(generated.glob(f'{name}_{source}_supplement_*_*_results.json')):
   rows=read(path);files[str(path)]={'sha256':sha(path),'rows':len(rows)}
   for raw in rows:
    key=(source,_record_key(raw));stored=needed.get(key)
    if stored is None or key in matched:continue
    if raw['system']!=stored['system'] or raw['user']!=stored['user']:continue
    outputs=raw['results'];assert len(outputs)==10,(i,key,'probe sample count')
    st=summarize_tool_call_predictions(outputs,raw['reference_answer'])
    for field in ('majority_count','majority_score','unique_majority','p_hat','consistency','valid_answer_count','total_samples'):
     assert getattr(st,field)==raw[field],(i,key,field,'raw statistic replay')
    assert (st.majority_answer==raw['majority_answer']=='' if st.majority_count==0 else tool_calls_equal(st.majority_answer,raw['majority_answer'])),(i,key,'raw majority replay')
    if not tool_calls_equal(st.majority_answer,stored['answer']):continue
    if float(stored['p_hat'])!=st.p_hat:continue
    if not (st.consistency and st.unique_majority and .25<=st.p_hat<=.75):continue
    if source=='skill':assert st.majority_count<st.total_samples,(i,key,'perfect majority excluded')
    assert tool_calls_equal(stored['answer'],raw['reference_answer']),(i,key,'Qer reference agreement')
    matched[key]={'raw_file':str(path),'p_hat':st.p_hat,'majority_count':st.majority_count}
 assert set(matched)==set(needed),(i,'plastic samples lacking fresh raw evidence',len(needed)-len(matched))
 receipt={'round':i,'checked_plastic_records':len(records),'all_ten_sample_statistics_replayed':True,'all_labels_agree_with_unique_parent_majority_and_Qer_synthetic_reference':True,'paper_difficulty_filter_passed':True,'original_raw_files':files,'utc':now()}
 write(R/f'audit/round{i}/ACQUISITION_ACCEPTANCE.json',receipt)
 print('RAW_ACQUISITION_ACCEPTED',i,len(records),flush=True)

def freeze(i,name,parent,qer,bank):
 if os.environ.get('SKILL_SP_FULL_RUN_AUDIT')!='1':return
 from skill_library.retention import benchmark_prompt_keys,_record_key,_user_key
 from skill_library.qer_retention import validate_proposal,digest
 from tool_call.grading import parse_tool_calls
 from datasets import load_from_disk
 dest=R/f'audit/round{i}';dest.mkdir(parents=True,exist_ok=True)
 expected=BASE if i==1 else str(STORAGE/f'models/qwen3-4b-ins_solver_v{i-1}/global_step_15/actor/huggingface')
 assert parent==expected,(parent,expected)
 expected_q=str(STORAGE/f'models/qwen3-4b-ins_questioner_v{i}/global_step_5/actor/huggingface');assert qer==expected_q
 pool=STORAGE/'generated_question/skill_solver_training_pool.json';records=read(pool);counts=Counter(x['data_source'] for x in records)
 assert 128<=len(records)<=int(os.environ.get('SKILL_SP_SOLVER_DATASET_SIZE','8000')) and counts['skill']==counts['explore'] and len(counts)==2,counts
 audit_acquisition(i,name,records)
 ds=load_from_disk(str(STORAGE/f'datasets/{name}'))['train'];assert len(ds)==len(records)
 forbidden,users,_=benchmark_prompt_keys(api_bank_eval_data_dir=str(API_BANK))
 assert not any(_record_key(x) in forbidden or _user_key(x) in users for x in records),'plastic benchmark overlap'
 shutil.copy2(pool,dest/'plastic.json')
 if os.environ.get('SKILL_SP_BASELINE')=='1':
  write(dest/'FROZEN_INPUTS.json',{'utc':now(),'round':i,'solver_parent':parent,'new_questioner':qer,'actual_plastic_count':len(records),'acquisition_receipt':str(dest/'ACQUISITION_ACCEPTANCE.json'),'acquisition_receipt_sha256':sha(dest/'ACQUISITION_ACCEPTANCE.json'),'source_counts':dict(counts),'plastic_sha256':sha(dest/'plastic.json'),'dataset_files_sha256':{str(p):sha(p) for p in (STORAGE/f'datasets/{name}/train').iterdir() if p.is_file()},'no_benchmark_prompt_overlap':True,'training_pool':str(pool),'training_bank':None,'bank_sha256':None,'retention_enabled':False})
  print('BASELINE_FROZEN_INPUT_ACCEPTED',i,len(records),dict(counts),flush=True)
  return
 anchors=read(bank);assert len(anchors)==256
 proposal_path=Path(bank+'.parent_probe.json');evidence={_record_key(x['record']):x for x in read(proposal_path)}
 prior=read(R/f'audit/round{i-1}/retention.json') if i>1 else [];old={_record_key(x) for x in prior};seen=set();plastic_keys={_record_key(x) for x in records}
 for a in anchors:
  v=validate_proposal(a['qer_proposal'],a['capability']);assert all(v[k]==a[k] for k in ['system','user','answer'])
  k=_record_key(a);assert k not in seen;seen.add(k);assert k not in forbidden and _user_key(a) not in users
  assert k not in plastic_keys,'plastic/retention overlap'
  if k not in old:
   e=evidence[k];calls=parse_tool_calls(e['response']);assert e['known'] and len(calls)==1 and digest(calls[0])==digest(json.loads(a['answer']))
 shutil.copy2(bank,dest/'retention.json')
 for suffix in ['.report.json','.candidates.json','.candidates.json.report.json','.parent_probe.json','.parent_probe.json.report.json']:
  p=Path(bank+suffix)
  if p.exists():shutil.copy2(p,dest/('retention'+suffix))
 write(dest/'FROZEN_INPUTS.json',{'utc':now(),'round':i,'solver_parent':parent,'new_questioner':qer,'actual_plastic_count':len(records),'acquisition_receipt':str(dest/'ACQUISITION_ACCEPTANCE.json'),'acquisition_receipt_sha256':sha(dest/'ACQUISITION_ACCEPTANCE.json'),'source_counts':dict(counts),'plastic_sha256':sha(dest/'plastic.json'),'bank_sha256':sha(dest/'retention.json'),'dataset_files_sha256':{str(p):sha(p) for p in (STORAGE/f'datasets/{name}/train').iterdir() if p.is_file()},'capacity':256,'no_benchmark_prompt_overlap':True,'new_anchor_parent_typed_exact_correct':True,'training_pool':str(pool),'training_bank':bank})
 print('FROZEN_INPUT_ACCEPTED',i,len(records),dict(counts),flush=True)

def projection_metrics(metrics):
    """The projection method is enabled on every step, even without conflict."""
    if metrics["actor/retention_projection_enabled"] != 1 or metrics.get("actor/retention_nll_add_enabled", 0):
        raise ValueError("Expected projection rather than additive NLL")
    if metrics["actor/cagrad_normalized"] != 0:
        raise ValueError("Expected unnormalized gradients")
    return {k: v for k, v in metrics.items() if k.startswith("actor/retention_projection_")}


def checkpoint_size(model):
    index = model / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    total = sum((model / shard).stat().st_size for shard in shards)
    if total <= 8_000_000_000:
        raise ValueError(f"Incomplete Qwen3-4B weights in {model}")
    return total


def training(i,role):
 steps=5 if role=='q' else 15
 name=f'qwen3-4b-ins_{"questioner" if role=="q" else "solver"}_v{i}'
 projection = os.environ.get('SKILL_SP_SOLVER_GRADIENT_METHOD') == 'retention_projection'
 evidence={}
 projected=[]
 for step in range(1,steps+1):
  path=R/f'metrics/{name}/step_{step}.json'; row=read(path)
  assert row['step']==step
  m=row['metrics']
  assert all(not isinstance(v,(float,int)) or math.isfinite(v) for v in m.values()),(name,step,'nonfinite')
  assert abs(m['actor/kl_coef']-.01)<1e-9,(name,step,'KL')
  assert role=='s' or not any(('retention_projection_enabled' in k or 'cagrad_stable_loss' in k) and v for k,v in m.items()),(name,step,'unexpected Questioner retention objective')
  if role == 's' and projection:
   projected.append(projection_metrics(m))
  evidence[str(path)]=sha(path)
 model=STORAGE/f'models/{name}/global_step_{steps}/actor/huggingface'
 weight_bytes=checkpoint_size(model)
 receipt={'role':role,'round':i,'steps':list(range(1,steps+1)),'model':str(model),'model_bytes':weight_bytes,'finite_metrics':True,'kl_coef':.01,'retention_enabled':False,'gradient_method':'standard GRPO','metric_files_sha256':evidence,'log_sha256':sha(R/f'logs/{role}{i}.log'),'utc':now()}
 if role=='s':
  inputs=read(R/f'audit/round{i}/FROZEN_INPUTS.json')
  assert sha(inputs['acquisition_receipt'])==inputs['acquisition_receipt_sha256']
  assert read(inputs['acquisition_receipt'])['checked_plastic_records']==inputs['actual_plastic_count']
  assert inputs['training_bank'] is not None
  assert sha(inputs['training_bank'])==inputs['bank_sha256']
  assert sha(R/f'audit/round{i}/plastic.json')==inputs['plastic_sha256']
  assert all(sha(p)==h for p,h in inputs['dataset_files_sha256'].items())
  if projection:
   receipt.update(retention_enabled=True, gradient_method='retention_projection',
                  retention_capacity=inputs['capacity'], bank_sha256=inputs['bank_sha256'],
                  projection_metrics=projected)
  receipt['frozen_inputs']=inputs
  receipt['fresh_supplements_and_optimizer_continuations']=[read(p) for p in sorted((R/f'audit/round{i}/refills').glob('*/REQUEST.json'))]
 if not projection:
  audit_additive_control(i, role, receipt)
 write(R/f'audit/{role}{i}_TRAINING_ACCEPTANCE.json',receipt)
 return str(model)
def replay(name,model):
 from tool_call.api_bank import load_api_bank_records
 from tool_call.grading import tool_calls_equal,parse_tool_calls
 gold={(x['level'],x['id']):x for x in load_api_bank_records(data_dir=str(API_BANK))}
 folder=STORAGE/'evaluation'/model.replace('/','_');path=folder/'results_api_bank.json';rows=[x for x in read(path) if 'system' in x];scores={}
 for x in rows:
  k=(x['level'],x['id']);assert k not in scores;g=gold[k];assert x['system']==g['system'] and x['user']==g['user'] and tool_calls_equal(x['answer'],g['answer'])
  responses=x.get('responses') or [x['response']];assert len(responses)==1
  score=int(any(tool_calls_equal(c,g['answer']) for c in parse_tool_calls(responses[0])));assert score==x['sample_scores'][0];scores[k]=score
 assert set(scores)==set(gold)
 settings=read(folder/'accuracy_api_bank.json');assert settings['num_samples']==1 and settings['temperature']==0 and settings['total']==597
 levels={}
 for level in sorted({k[0] for k in gold}):
  v=[s for k,s in scores.items() if k[0]==level];levels[level]={'correct':sum(v),'total':len(v),'acc_pct':100*sum(v)/len(v)}
 a={'name':name,'model':model,'correct':sum(scores.values()),'total':597,'acc_pct':100*sum(scores.values())/597,'levels':levels,'replayed':True,'unparseable':sum(not parse_tool_calls(x['responses'][0]) for x in rows),'multiple_calls':sum(len(parse_tool_calls(x['responses'][0]))>1 for x in rows),'file_sha256':sha(path),'path':str(path),'utc':now()}
 write(R/f'audit/{name}_GREEDY_ACCEPTANCE.json',a);results=read(R/'INTERIM_RESULTS.json') if (R/'INTERIM_RESULTS.json').exists() else {};results[name]=a;write(R/'INTERIM_RESULTS.json',results);print('GREEDY_ACCEPTED',name,a['acc_pct'],flush=True);return a

def audit_additive_control(i, role, receipt):
 """Check the matched-initialization additive control separately from fresh projection."""
 if role=='s':
  nll=[]
  for step in range(1,16):
   m=read(R/f'metrics/qwen3-4b-ins_solver_v{i}/step_{step}.json')['metrics']
   assert m['actor/retention_nll_add_enabled']==1 and m['actor/retention_projection_enabled']==0
   assert m['actor/cagrad_normalized']==0
   assert m['actor/cagrad_plastic_coefficient']==m['actor/cagrad_stable_coefficient']==1
   assert abs(m['actor/retention_nll_alpha']-.5)<1e-12
   assert math.isclose(m['actor/cagrad_stable_loss'], .5*m['actor/cagrad_stable_entropy'], rel_tol=1e-5, abs_tol=1e-7)
   nll.append({k:v for k,v in m.items() if 'retention_nll' in k or k in ('actor/cagrad_stable_loss','actor/cagrad_stable_entropy','actor/cagrad_combined_grad_norm')})
  receipt.update(retention_enabled=True,gradient_method='additive dynamic-bank NLL',alpha=.5,retention_capacity=256,bank_sha256=read(R/f'audit/round{i}/FROZEN_INPUTS.json')['bank_sha256'],nll_metrics=nll)
 elif i==1:receipt.update(training_reused_from=read(R/'audit/MATCHED_S1_INPUTS.json')['reference'],fresh_training=False)


def finalize():
 projection = os.environ.get('SKILL_SP_SOLVER_GRADIENT_METHOD') == 'retention_projection'
 results={'Base':replay('Base',BASE)};train={}
 for i in range(1,6):
  q=training(i,'q');solver=training(i,'s')
  train[f'q{i}']=read(R/f'audit/q{i}_TRAINING_ACCEPTANCE.json');train[f's{i}']=read(R/f'audit/s{i}_TRAINING_ACCEPTANCE.json')
  if projection:
   request=read(R/f'audit/q{i}_REQUEST.json')
   assert request['questioner_parent']==(BASE if i==1 else train[f'q{i-1}']['model'])
   assert request['solver_for_reward']==(BASE if i==1 else train[f's{i-1}']['model'])
   assert q==request['expected_model']
  results[f'S{i}']=replay(f'S{i}',solver)
 avg8={n:read(R/f'temperature1/{n}_ACCEPTANCE.json') for n in results}
 assert all(v['raw_scores_replayed'] and v['total']==4776 for v in avg8.values())
 if projection:
  fixed=None
  title='Qwen3-4B API-Bank RGSP'
  description='The Questioner maintains the reference bank across five rounds of retention projection.'
 else:
  fixed=read(R/'banks/FIXED_BANK_ACCEPTANCE.json');assert sha(fixed['bank'])==fixed['bank_sha256']
  assert train['s1']['bank_sha256']==fixed['bank_sha256']
  title='Qwen3-4B API-Bank Dynamic NLL alpha=0.5'
  description='Additive NLL with a matched initial reference bank.'
 bank_history={str(i):{'sha256':train[f's{i}']['bank_sha256'],'report':read(R/f'audit/round{i}/retention.report.json')} for i in range(1,6)}
 write(R/'FINAL_RESULTS.json',dict(status='complete',protocol=read(R/'PROTOCOL.json'),results=results,temperature1_avg8=avg8,training=train,initial_bank=fixed,bank_history=bank_history,all_eval_scores_replayed=True,utc=now()))
 lines=['# '+title,'',description,'','| Model | Greedy | T1 avg@8 |','|---|---:|---:|']
 for name,v in results.items():lines.append(f"| {name} | {v['acc_pct']:.4f}% | {avg8[name]['acc_pct']:.4f}% |")
 (R/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['phase','freeze','training','replay','finalize']);p.add_argument('--phase');p.add_argument('--round',type=int);p.add_argument('--name');p.add_argument('--parent');p.add_argument('--qer');p.add_argument('--bank');p.add_argument('--role');p.add_argument('--model');a=p.parse_args()
 if a.action=='phase':phase(a.phase)
 elif a.action=='freeze':freeze(a.round,a.name,a.parent,a.qer,a.bank)
 elif a.action=='training':training(a.round,a.role)
 elif a.action=='replay':replay(a.name,a.model)
 else:finalize()
