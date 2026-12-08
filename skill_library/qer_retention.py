"""Qer-authored, independently checked tool-call retention bank.

Qer writes the tools, request, observation, and answer. Rendering only exposes
those fields in a fixed interface; it never invents or repairs answer values.
Benchmark prompts are read exclusively for exclusion, never shown to Qer.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from collections import Counter
from pathlib import Path
from skill_library.retention import _record_key, _user_key, benchmark_prompt_keys
from tool_call.grading import score_tool_call_response, parse_tool_calls

FAMILIES = ('protocol_compliance','reference_grounding','representation_fidelity')
TYPES = {'string':str, 'integer':int, 'number':(int,float), 'boolean':bool}

def dump(path, value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(p)

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def typed(value, kind):
    if kind not in TYPES or not isinstance(value,TYPES[kind]): return False
    if kind in ('number','integer') and isinstance(value,bool): return False
    if isinstance(value,float):
        import math
        return math.isfinite(value)
    return True

def validate_proposal(p, family):
    """Check exact interface, unique operation, required fields and evidence.

    The request's operation is a tool *description*, not an answer tool name.
    All answer parameters must equal explicit request inputs/observation values.
    """
    if not isinstance(p,dict) or set(p)!={'tools','request','observation','answer'}:
        raise ValueError('proposal_fields')
    tools=p['tools'];request=p['request'];obs=p['observation'];answer=p['answer']
    if not isinstance(tools,list) or not 2<=len(tools)<=4: raise ValueError('tools_count')
    names=set();descriptions=set()
    for t in tools:
        if not isinstance(t,dict) or set(t)!={'name','description','parameters'}: raise ValueError('tool_fields')
        if not all(isinstance(t[k],str) and t[k].strip() for k in ('name','description')): raise ValueError('tool_strings')
        import re
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',t['name']): raise ValueError('tool_identifier')
        if t['name'] in names or t['description'] in descriptions: raise ValueError('duplicate_tools')
        names.add(t['name']);descriptions.add(t['description'])
        fields=t['parameters']
        if not isinstance(fields,dict) or not 2<=len(fields)<=6: raise ValueError('parameters_count')
        for name,field in fields.items():
            if not isinstance(name,str) or not isinstance(field,dict) or set(field)!={'type','required'}: raise ValueError('parameter_fields')
            if field['type'] not in TYPES or type(field['required']) is not bool: raise ValueError('parameter_type')
    if not isinstance(request,dict) or set(request)!={'operation','inputs','bindings'}: raise ValueError('request_fields')
    if not isinstance(request['inputs'],dict) or not isinstance(request['bindings'],dict) or not isinstance(obs,dict): raise ValueError('evidence_fields')
    matches=[t for t in tools if t['description']==request['operation']]
    if len(matches)!=1: raise ValueError('operation_not_unique')
    tool=matches[0];fields=tool['parameters'];expected=dict(request['inputs'])
    if set(expected)&set(request['bindings']): raise ValueError('ambiguous_binding')
    for param,source in request['bindings'].items():
        if not isinstance(source,str) or source not in obs: raise ValueError('ungrounded_binding')
        expected[param]=obs[source]
    if not set(expected)<=set(fields): raise ValueError('unknown_parameter')
    if any(f['required'] and k not in expected for k,f in fields.items()): raise ValueError('missing_required')
    if any(not typed(v,fields[k]['type']) for k,v in expected.items()): raise ValueError('representation_mismatch')
    if not isinstance(answer,dict) or set(answer)!={'name','parameters'}: raise ValueError('answer_fields')
    expected_call={'name':tool['name'],'parameters':expected}
    # Canonical JSON comparison distinguishes booleans, integers and strings.
    if digest(answer)!=digest(expected_call): raise ValueError('answer_not_exactly_grounded')
    if family=='reference_grounding' and (not request['bindings'] or len(obs)<2): raise ValueError('grounding_family_missing_observation')
    if family=='representation_fidelity' and not any(isinstance(v,str) and (v in ('false','true','null','03','3.0','+3','-3','1e3') or '\\' in v or '"' in v) for v in expected.values()): raise ValueError('representation_family_missing_typed_literal')
    if family=='protocol_compliance' and not any(not f['required'] and k not in expected for k,f in fields.items()): raise ValueError('protocol_missing_omitted_optional')
    system=('You are a tool-calling assistant. Make exactly one tool call. '
        'Follow the declared interface exactly, copy grounded values without invention, '
        'and preserve every declared representation.\n\nAvailable Tools:\n')
    for t in tools:
        signature=', '.join(k+('' if f['required'] else '?')+': '+f['type'] for k,f in t['parameters'].items())
        system+=t['name']+'('+signature+') — '+t['description']+'\n'
    system+='\nOutput exactly one call in this format:\n<tool_call>\n{"name": "ToolName", "parameters": {"parameter": "value"}}\n</tool_call>'
    user='**Dialogue Records History**\n'
    if obs: user+='<obs>'+json.dumps(obs,ensure_ascii=False)+'</obs>\n'
    user+='<user>I need to '+request['operation']+'. '
    if request['inputs']:
        user+='Use these supplied input values (JSON): '+json.dumps(request['inputs'],ensure_ascii=False)+'. String delimiters are not part of the string values. '
    for k,source in request['bindings'].items():
        user+='For '+k+', use the exact value of the '+json.dumps(source)+' key in the observation above. '
    user+='Use only these requested parameters.</user>\nBased on our conversation above, please only make one tool call to solve my need.'
    return {'system':system,'user':user,'answer':json.dumps(answer,ensure_ascii=False,sort_keys=True),'capability':family,'retention_group':'capability:'+family,'retention_source':'qer_generated_verified','cagrad_objective':'stable','qer_proposal':p,'qer_proposal_sha256':digest(p)}

def proposal_messages(family, index):
    guidance={
      'protocol_compliance':'Give the target tool at least one optional parameter that is deliberately absent from the request and answer. Include required and optional fields; never invent defaults.',
      'reference_grounding':'Use a prior observation with at least two distinct IDs or tokens. Use a binding from a requested parameter to the correct observation key. Include a distractor observation value.',
      'representation_fidelity':'Use at least one required string parameter with a typed-looking literal such as "false", "03", "null", "3.0", or a string containing a quote or backslash. Preserve it as a JSON string.'}[family]
    spec=('You are maintaining a retention set of tool-call capabilities. Create a fresh synthetic interface example. '
      'Write every tool, request, observation and correct answer yourself. Do not use any known benchmark example. '
      'Return exactly one JSON object and nothing else, with exactly these keys: tools, request, observation, answer. '
      'tools is an array of 2-4 distinct tool objects, each with name (identifier), description (unique operation description), '
      'parameters (object mapping 2-6 parameter names to {"type":"string|integer|number|boolean", "required":true|false}). '
      'request has exactly operation (copy the desired tool description exactly, never its name), inputs (literal argument values), '
      'bindings (parameter name -> observation key, empty when unused). observation is an object of prior values, empty when unused. '
      'answer has exactly name and parameters: choose the tool whose description equals request.operation; include exactly all inputs '
      'and resolved bindings, satisfy every required parameter, omit unspecified optional ones. Do not put answers or tool names inside operation. '
      'Use realistic and varied domains, parameter names, synthetic names, IDs and values. '+guidance)
    example={'tools':[{'name':'ArchiveItem','description':'archive a document','parameters':{'item_id':{'type':'string','required':True},'label':{'type':'string','required':True},'notify':{'type':'boolean','required':False}}},{'name':'DeleteItem','description':'delete a document','parameters':{'item_id':{'type':'string','required':True},'force':{'type':'boolean','required':False}}}], 'request':{'operation':'archive a document','inputs':{'label':'03'},'bindings':{'item_id':'latest_item'}},'observation':{'latest_item':'DOC-A9','older_item':'DOC-B7'},'answer':{'name':'ArchiveItem','parameters':{'item_id':'DOC-A9','label':'03'}}}
    domains=('travel reservations','music playlists','medical appointments','warehouse shipments','account profiles','calendar events','software artifacts','weather alerts')
    spec+=' The capability name describes what the solver must preserve, not the topic of the tools. Do not generate tools that verify protocols or validate fidelity. Use exactly two tools. No object/array types, no defaults, no extra metadata. Inputs and bindings must be disjoint. Bindings contain bare observation keys, never observation.key paths. Here is one complete correct example; create a different domain and fresh values: '+json.dumps(example)
    extra=''
    if family=='representation_fidelity':
        literal=('false','03','null','3.0','true','+3','-3','1e3')[index%8]
        extra=f' MANDATORY: target tool has a required parameter literal_text with type string. Set request.inputs.literal_text to the JSON string {json.dumps(literal)}. Set answer.parameters.literal_text to the exact same JSON STRING {json.dumps(literal)}. Do not convert it to number or boolean. Use empty bindings and empty observation for this example.'
    elif family=='protocol_compliance':
        extra=' Use empty bindings and empty observation. Target has 2 required fields and 1 optional field; include only the 2 required fields in inputs and answer. The optional field MUST be absent.'
    else:
        extra=' Use exactly ONE binding for one required target field. Do NOT also put that field in inputs. Use one other required field in inputs. Both binding and input must be TARGET tool parameters. The binding value is an observation KEY, not a literal value. Resolve and include both fields in answer.'
    return [{'role':'system','content':spec},{'role':'user','content':f'Create a fresh example in {domains[index%len(domains)]}. Important: request.operation is EXACTLY a tool DESCRIPTION sentence, not a tool name. Use exactly two tools. {extra} Include a fresh identifier with suffix R{index} in your requested values. Only JSON; no extra text.'}]

def make_engine(model, seed):
    import vllm
    return vllm.LLM(model=model,trust_remote_code=False,max_model_len=16384,max_num_batched_tokens=16384,
      gpu_memory_utilization=.45,enforce_eager=True,enable_chunked_prefill=True,seed=seed)

def propose(args):
    import vllm
    from transformers import AutoTokenizer
    from utils.vllm_utils import shutdown_vllm_model
    tok=AutoTokenizer.from_pretrained(args.model); llm=make_engine(args.model,args.seed)
    records=[];raw=[];rejections=Counter();seen=set();families=[args.family] if getattr(args,'family',None) else FAMILIES
    try:
      for start in range(0,args.count,96):
        indices=list(range(start,min(start+96,args.count)))
        prompts=[tok.apply_chat_template(proposal_messages(families[i%len(families)],args.seed*100000+i),tokenize=False,add_generation_prompt=True) for i in indices]
        outputs=llm.generate(prompts,vllm.SamplingParams(temperature=1,top_p=.95,max_tokens=4096),use_tqdm=False)
        for i,out in zip(indices,outputs):
          text=out.outputs[0].text; entry={'index':i,'family':families[i%len(families)],'raw':text,'finish_reason':out.outputs[0].finish_reason,'qer_model':args.model}
          try:
            p=json.loads(text.strip()); record=validate_proposal(p,families[i%len(families)]);key=_record_key(record)
            if key in seen: raise ValueError('duplicate_prompt')
            seen.add(key);record.update(qer_model=args.model,qer_round=args.round,qer_raw_index=i,qer_seed=args.seed)
            records.append(record);entry['accepted']=True
          except (ValueError,TypeError,KeyError) as e:
            rejections[str(e)[:100]]+=1;entry.update(accepted=False,rejection=str(e))
          raw.append(entry)
        dump(args.output,records);dump(args.output+'.raw.json',raw)
        dump(args.output+'.report.json',{'generated':len(raw),'accepted':len(records),'rejected':dict(rejections),'qer_model':args.model,'round':args.round,'no_template_fallback':True})
        print(f'QER_PROPOSALS generated={len(raw)} verified={len(records)} rejected={dict(rejections)}',flush=True)
    finally: shutdown_vllm_model(llm)

def probe(args):
    import vllm
    from transformers import AutoTokenizer
    from utils.vllm_utils import shutdown_vllm_model
    records=json.loads(Path(args.input).read_text())
    if args.previous:
      previous=json.loads(Path(args.previous).read_text())
      old_by_key={_record_key(r):r for r in previous}
      for r in records:
        old=old_by_key.get(_record_key(r),{})
        for key in ('retention_first_round','retention_last_probe_round'):
          if key in old: r[key]=old[key]
      keys={_record_key(r) for r in records}
      records+=[r for r in previous if _record_key(r) not in keys]
    forbidden,forbidden_users,counts=benchmark_prompt_keys(api_bank_eval_data_dir=args.api_bank)
    if args.plastic_pool:
      for r in json.loads(Path(args.plastic_pool).read_text()):
        forbidden.add(_record_key(r));forbidden_users.add(_user_key(r))
    excluded=0; valid=[]
    for r in records:
      # Revalidate carried records and exclude eval/plastic overlap before probing.
      try:
        verified=validate_proposal(r['qer_proposal'],r['capability'])
        if any(r[k]!=verified[k] for k in ('system','user','answer')): raise ValueError('stored_record_differs_from_validated_proposal')
      except (KeyError,ValueError,TypeError): excluded+=1;continue
      if _record_key(r) in forbidden or _user_key(r) in forbidden_users: excluded+=1;continue
      valid.append(r)
    tok=AutoTokenizer.from_pretrained(args.model);llm=make_engine(args.model,0)
    evidence=[]
    try:
      for start in range(0,len(valid),96):
        batch=valid[start:start+96]
        prompts=[tok.apply_chat_template([{'role':'system','content':r['system']},{'role':'user','content':r['user']}],tokenize=False,add_generation_prompt=True) for r in batch]
        outputs=llm.generate(prompts,vllm.SamplingParams(temperature=0,max_tokens=8192,skip_special_tokens=False,stop_token_ids=[tok.eos_token_id]),use_tqdm=False)
        for r,out in zip(batch,outputs):
          text=out.outputs[0].text;scores=score_tool_call_response(text,r['answer'],require_single_call=True)
          calls=parse_tool_calls(text)
          exact_typed=len(calls)==1 and digest(calls[0])==digest(json.loads(r['answer']))
          scores['exact_typed_accuracy']=float(exact_typed)
          evidence.append({'record':r,'response':text,'scores':scores,'solver_model':args.model,'known':exact_typed and scores['format']==1,'finish_reason':out.outputs[0].finish_reason,'response_token_ids':list(out.outputs[0].token_ids)})
        dump(args.output,evidence)
        print(f'PARENT_PROBE scored={len(evidence)}/{len(valid)} known={sum(e["known"] for e in evidence)}',flush=True)
    finally: shutdown_vllm_model(llm)
    dump(args.output+'.report.json',{'scored':len(evidence),'known':sum(e['known'] for e in evidence),'excluded':excluded,'benchmark_counts':counts,'benchmark_content_shown_to_qer':False})

def select_bank(evidence, size, round_index, previous):
    """Keep known anchors; prioritize measured forgetting; refresh 25%/family.

    Only candidates the current solver passes are admitted as new anchors.
    Previously known anchors remain eligible after a current failure (retention).
    """
    previous_keys={_record_key(r) for r in previous}; groups={f:[] for f in FAMILIES}
    for e in evidence:
      r=dict(e['record']);old=_record_key(r) in previous_keys
      if not old and not e['known']: continue
      r.update(retention_first_round=r.get('retention_first_round',round_index),retention_last_probe_round=round_index,retention_current_correct=bool(e['known']),retention_solver_model=e['solver_model'])
      groups[r['capability']].append((r,old,not e['known']))
    selected=[]
    for i,family in enumerate(FAMILIES):
      quota=size//3+(i<size%3);items=groups[family]
      old=sorted([r for r,is_old,forgotten in items if is_old],key=lambda r:(r['retention_current_correct'],digest(r['qer_proposal'])))
      fresh=sorted([r for r,is_old,_ in items if not is_old],key=lambda r:digest(r['qer_proposal']))
      forgotten_count=sum(not r['retention_current_correct'] for r in old)
      keep=min(len(old),max(quota-quota//4,min(quota,forgotten_count))) if old else 0
      chosen=old[:keep]+fresh[:quota-keep]
      if len(chosen)<quota: chosen+=old[keep:keep+quota-len(chosen)]
      if len(chosen)!=quota: raise RuntimeError(f'insufficient verified known {family}: {len(chosen)}/{quota}; no fallback')
      selected+=chosen
    return selected

def select(args):
    evidence=json.loads(Path(args.input).read_text());previous=json.loads(Path(args.previous).read_text()) if args.previous else []
    selected=select_bank(evidence,args.size,args.round,previous)
    oldkeys={_record_key(r) for r in previous}
    dump(args.output,selected)
    dump(args.output+'.report.json',{'mode':'qer_maintained','size':len(selected),'round':args.round,'family_counts':dict(Counter(r['capability'] for r in selected)),
      'retained_previous':sum(_record_key(r) in oldkeys for r in selected),'newly_admitted':sum(_record_key(r) not in oldkeys for r in selected),
      'forgotten_anchors_retained':sum(not r['retention_current_correct'] for r in selected),'bank_sha256':digest(selected),
      'reference_origin':'Qer answer, exact schema/type/request/observation checked; no repair','stable_objective':'existing canonical tool-call NLL','fallback':None})
    print(f'BANK_SELECTED size={len(selected)}',flush=True)

def check(args):
    records=json.loads(Path(args.input).read_text())
    forbidden,users,counts=benchmark_prompt_keys(api_bank_eval_data_dir=args.api_bank)
    if args.plastic_pool:
        for r in json.loads(Path(args.plastic_pool).read_text()):
            forbidden.add(_record_key(r));users.add(_user_key(r))
    seen=set()
    if len(records)!=args.size: raise ValueError('bank_capacity_mismatch')
    for r in records:
        validated=validate_proposal(r['qer_proposal'],r['capability'])
        if any(r[k]!=validated[k] for k in ('system','user','answer')): raise ValueError('stored_record_mismatch')
        key=_record_key(r)
        if key in seen: raise ValueError('duplicate_bank_record')
        if key in forbidden or _user_key(r) in users: raise ValueError('bank_benchmark_or_plastic_overlap')
        seen.add(key)
    print(json.dumps({'checked':len(records),'bank_sha256':digest(records),'overlaps':0,'benchmark_counts':counts}),flush=True)

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('propose');p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=768);p.add_argument('--seed',type=int,default=1);p.add_argument('--round',type=int,required=True);p.add_argument('--family',choices=FAMILIES)
    p=sub.add_parser('probe');p.add_argument('--model',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--previous',default='');p.add_argument('--api-bank',required=True);p.add_argument('--plastic-pool',default='')
    p=sub.add_parser('select');p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--previous',default='');p.add_argument('--size',type=int,default=256);p.add_argument('--round',type=int,required=True)
    p=sub.add_parser('check');p.add_argument('--input',required=True);p.add_argument('--size',type=int,default=256);p.add_argument('--api-bank',required=True);p.add_argument('--plastic-pool',default='')
    args=parser.parse_args();{'propose':propose,'probe':probe,'select':select,'check':check}[args.command](args)
if __name__=='__main__': main()
