"""Open capability generation with exact, replayable next-call supervision.

Freedom is in skills, domains, interfaces, types and reference structure.
Labels must still be entailed by explicit request inputs and observations.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re

VERSION = 'free_v1'
KINDS = ('string', 'integer', 'number', 'boolean', 'object', 'array')


def load_proposal(text):
    from utils.retention_generation import parse_json
    return parse_json(text)


def json_value(value, depth=0):
    if depth > 12:
        raise ValueError('json_nesting_limit')
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            json_value(item, depth+1)
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            json_value(item, depth+1)
        return
    raise ValueError('invalid_json_value')


def type_matches(value, kind):
    return {
        'string': type(value) is str,
        'integer': type(value) is int,
        'number': type(value) in (int, float),
        'boolean': type(value) is bool,
        'object': isinstance(value, dict),
        'array': isinstance(value, list),
    }.get(kind, False)


def parameter_map(tool):
    fields=tool['parameters']
    if isinstance(fields,list):
        result={}
        for field in fields:
            if not isinstance(field,dict) or set(field)!={'name','type','required'}:
                raise ValueError('parameter_fields')
            name=field['name']
            if not isinstance(name,str) or not name or name in result:
                raise ValueError('duplicate_parameter')
            result[name]={'type':field['type'],'required':field['required']}
        return result
    return fields


def resolve(observation, pointer):
    """RFC 6901 pointer with strict array indices; legacy bare keys forbidden."""
    if not isinstance(pointer, str) or not pointer.startswith('/'):
        raise ValueError('binding_requires_json_pointer')
    value = observation
    for escaped in pointer[1:].split('/'):
        if re.search(r'~(?![01])', escaped):
            raise ValueError('invalid_pointer_escape')
        part = escaped.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', part) and int(part) < len(value):
            value = value[int(part)]
        else:
            raise ValueError('ungrounded_binding')
    return value


def validate_proposal(p, family=None):
    from .qer_retention import digest
    required = {'version', 'capability', 'tools', 'request', 'observation', 'answer'}
    if not isinstance(p, dict) or set(p) != required or p['version'] != VERSION:
        raise ValueError('free_proposal_fields')
    capability = p['capability']
    if not isinstance(capability, str) or not re.fullmatch(r'[a-z][a-z0-9_]{2,79}', capability):
        raise ValueError('capability_label')
    if family is not None and family != capability:
        raise ValueError('capability_record_mismatch')
    json_value(p)
    tools = p['tools']
    if not isinstance(tools, list) or not 1 <= len(tools) <= 8:
        raise ValueError('tools_count')
    names, descriptions = set(), set()
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {'name', 'description', 'parameters'}:
            raise ValueError('tool_fields')
        if not isinstance(tool['name'], str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', tool['name']):
            raise ValueError('tool_identifier')
        if not isinstance(tool['description'], str) or not tool['description'].strip():
            raise ValueError('tool_description')
        if tool['name'] in names or tool['description'] in descriptions:
            raise ValueError('duplicate_tools')
        names.add(tool['name']); descriptions.add(tool['description'])
        fields = parameter_map(tool)
        if not isinstance(fields, dict) or len(fields) > 12:
            raise ValueError('parameter_count')
        for key, field in fields.items():
            if not key or not isinstance(field, dict) or set(field) != {'type', 'required'}:
                raise ValueError('parameter_fields')
            if field['type'] not in KINDS or type(field['required']) is not bool:
                raise ValueError('parameter_type')
    request, observation, answer = p['request'], p['observation'], p['answer']
    if not isinstance(request, dict) or set(request) != {'operation', 'inputs', 'bindings'}:
        raise ValueError('request_fields')
    if not all(isinstance(x, dict) for x in (request['inputs'], request['bindings'], observation)):
        raise ValueError('evidence_fields')
    matches = [t for t in tools if t['description'] == request['operation']]
    if len(matches) != 1:
        raise ValueError('operation_not_unique')
    target = matches[0]; fields = parameter_map(target); expected = dict(request['inputs'])
    if set(expected) & set(request['bindings']):
        raise ValueError('ambiguous_binding')
    for param, pointer in request['bindings'].items():
        expected[param] = resolve(observation, pointer)
    if not set(expected) <= set(fields):
        raise ValueError('unknown_parameter')
    if any(f['required'] and k not in expected for k, f in fields.items()):
        raise ValueError('missing_required')
    if any(not type_matches(v, fields[k]['type']) for k, v in expected.items()):
        raise ValueError('representation_mismatch')
    if digest(answer) != digest({'name': target['name'], 'parameters': expected}):
        raise ValueError('answer_not_exactly_grounded')
    system = ('You are a tool-calling assistant. Make exactly one tool call. '
              'Follow the declared interface exactly, copy grounded values without invention, '
              'and preserve every declared representation.\n\nAvailable Tools:\n')
    system += '\n'.join(json.dumps(dict(t,parameters=parameter_map(t)), ensure_ascii=False, sort_keys=True) for t in tools)
    system += '\n\nOutput exactly one call in this format:\n<tool_call>\n{"name": "ToolName", "parameters": {"parameter": "value"}}\n</tool_call>\n'
    user = '**Dialogue Records History**\n'
    if observation:
        user += '<obs>'+json.dumps(observation, ensure_ascii=False)+'</obs>\n'
    user += '<user>I need to '+request['operation']+'. '
    if request['inputs']:
        user += 'Use these explicit input values (JSON): '+json.dumps(request['inputs'], ensure_ascii=False)+'. '
    for param, pointer in request['bindings'].items():
        user += 'For '+json.dumps(param)+', use the exact value at JSON pointer '+json.dumps(pointer)+' in the observation. '
    user += 'Use only these requested parameters.</user>\nMake the next tool call.'
    return {'system': system, 'user': user, 'answer': json.dumps(answer, ensure_ascii=False, sort_keys=True),
            'capability': capability, 'retention_group': 'capability:'+capability,
            'retention_source': 'qer_free_generated_verified', 'cagrad_objective': 'stable',
            'qer_proposal': p, 'qer_proposal_sha256': digest(p)}


def proposal_json_schema():
    def obj(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}
    # Finite JSON nesting is a serialization/resource limit, not a task template.
    primitive = [{'type': t} for t in ('string','integer','number','boolean','null')]
    definitions = {'value0': {'anyOf': primitive}}
    for depth in range(1, 4):
        child = {'$ref': '#/$defs/value'+str(depth-1)}
        definitions['value'+str(depth)] = {'anyOf': primitive+[
            {'type':'array','items':child}, {'type':'object','additionalProperties':child}]}
    values = {'type':'object','additionalProperties':{'$ref':'#/$defs/value3'}}
    field = obj({'name':{'type':'string'}, 'type':{'type':'string','enum':list(KINDS)}, 'required':{'type':'boolean'}})
    tool = obj({'name':{'type':'string'}, 'description':{'type':'string'},
                'parameters':{'type':'array','items':field,'maxItems':12}})
    result = obj({'version':{'type':'string','enum':[VERSION]}, 'capability':{'type':'string'},
        'tools':{'type':'array','items':tool,'minItems':1,'maxItems':8},
        'request':obj({'operation':{'type':'string'}, 'inputs':values,
                       'bindings':{'type':'object','additionalProperties':{'type':'string'}}}),
        'observation':values, 'answer':obj({'name':{'type':'string'},'parameters':values})})
    result['$defs'] = definitions
    return result


def proposal_messages(index, context=None):
    spec = ('You maintain a diverse retention bank of tool-calling abilities. Invent one fresh synthetic task '
        'whose ability is useful to preserve. Choose the capability label, domain, tool names, number of tools, '
        'parameter schema and reference structure yourself. There are no fixed capability families, quotas, '
        'domains, literal values or prescribed examples. You may use direct arguments, optional parameters, '
        'multiple observation bindings, nested object/array arguments and distractor observations. Vary structures '
        'across tasks and preserve useful abilities represented by the provided current learning context. '
        'Return one JSON object with version="free_v1", capability (a short lowercase snake_case label), tools, '
        'request, observation, answer. Each tool has name, unique description, parameters. parameters is an ARRAY '
        'of field definitions, each with name (the actual argument name), type '
        '(string/integer/number/boolean/object/array) and required (boolean). It is not a JSON Schema object; '
        'do not invent fields named properties or additionalProperties. The keys in request.inputs and '
        'request.bindings must be actual field names declared in that tool parameter array. Choose 1-8 tools and 0-12 '
        'parameters per tool. request contains operation (exactly the desired tool DESCRIPTION, not its name), '
        'inputs (explicit typed argument values) and bindings (parameter -> RFC6901 pointer into observation, '
        'such as /active/id or /items/0/code). Inputs and bindings must be disjoint. observation is an object, '
        'possibly empty. answer contains name and parameters: choose the unique matching tool and include '
        'exactly the inputs plus resolved bindings, all required fields, and no unrequested fields. Every answer '
        'value must be grounded in the inputs or observation. This is one next call, not an unverified multi-call '
        'workflow. Use JSON nesting at most three container levels inside a value. Create fresh values and '
        'interfaces; never copy context examples or any benchmark. Do not add explanations outside JSON.')
    user = 'Create a new retention task. Independent sample '+str(index)+'.'
    if context:
        user += '\nCurrent training-only context (guide capability choice; do not copy):\n'+json.dumps(context,ensure_ascii=False)
    return [{'role':'system','content':spec}, {'role':'user','content':user}]


def structure(record):
    p = record['qer_proposal']; req = p['request']; answer = p['answer']
    target = next(t for t in p['tools'] if t['name'] == answer['name'])
    return (record['capability'], len(p['tools']), len(req['bindings']),
            tuple(sorted((v['type'],v['required'],k in req['inputs'],k in req['bindings'])
                         for k,v in parameter_map(target).items())))


def select_bank(evidence, size, round_index, previous):
    from .retention import _record_key
    from .qer_retention import digest
    structure_fn = structure
    if os.getenv('SKILL_SP_QER_RETENTION_GENERATION')=='general_v2':
        from .qer_retention_general import structure as structure_fn
    old_keys = {_record_key(r) for r in previous}
    by_key = {}
    for e in evidence:
        r = dict(e['record']); key = _record_key(r)
        if key not in old_keys and not e['known']:
            continue
        r.update(retention_first_round=r.get('retention_first_round',round_index),
                 retention_last_probe_round=round_index,retention_current_correct=bool(e['known']),
                 retention_solver_model=e['solver_model'])
        by_key[key] = r
    old = [r for k,r in by_key.items() if k in old_keys]
    fresh = [r for k,r in by_key.items() if k not in old_keys]
    old.sort(key=lambda r:(r['retention_current_correct'],digest(r['qer_proposal'])))
    forgotten = sum(not r['retention_current_correct'] for r in old)
    refresh = min(63, size//4)
    keep = min(len(old),max(size-refresh,min(size,forgotten))) if old_keys else 0
    chosen = old[:keep]; counts = Counter(structure_fn(r) for r in chosen)
    # Prefer currently underrepresented structures, without fixed family quotas.
    while fresh and len(chosen) < size:
        r = min(fresh,key=lambda r:(counts[structure_fn(r)],digest(r['qer_proposal'])))
        fresh.remove(r); chosen.append(r); counts[structure_fn(r)] += 1
    chosen.extend(old[keep:keep+max(0,size-len(chosen))])
    if len(chosen) != size:
        raise RuntimeError(f'insufficient verified free retention anchors {len(chosen)}/{size}; no fallback')
    return chosen


def propose(args):
    import vllm
    from transformers import AutoTokenizer
    from .qer_retention import make_engine, dump
    from .retention import _record_key
    from utils.vllm_utils import shutdown_vllm_model, chat_template_kwargs
    from utils.retention_generation import json_sampling_kwargs, stop_token_ids
    from .qer_retention import generation_mode
    if generation_mode()!='general_v2':
        raise ValueError('The open API-Bank generator is enabled only for general_v2')
    if getattr(args,'family',None):
        raise ValueError('general_v2 does not use fixed-family proposal quotas')
    from .qer_retention_general import proposal_messages as make_messages, proposal_json_schema as make_schema, validate_proposal as validate
    context = json.loads(Path(args.context).read_text()) if getattr(args,'context','') else None
    if context is not None and (context.get('qer_model')!=args.model or context.get('round')!=args.round):
        raise ValueError('API-Bank retention generation context lineage mismatch')
    tok = AutoTokenizer.from_pretrained(args.model); llm = make_engine(args.model,args.seed)
    records=[];raw=[];rejections=Counter();seen=set()
    try:
        for start in range(0,args.count,48):
            indices=range(start,min(start+48,args.count))
            prompts=[tok.apply_chat_template(make_messages(args.seed*100000+i,context),tokenize=False,add_generation_prompt=True,**chat_template_kwargs()) for i in indices]
            outputs=llm.generate(prompts,vllm.SamplingParams(temperature=1,top_p=.95,
                max_tokens=int(os.getenv('SKILL_SP_QER_RETENTION_MAX_TOKENS','8192')),
                stop_token_ids=stop_token_ids(tok),
                **json_sampling_kwargs(make_schema())),use_tqdm=False)
            for i,out in zip(indices,outputs):
                completion=out.outputs[0]
                entry={'index':i,'raw':completion.text,'finish_reason':completion.finish_reason,'qer_model':args.model}
                try:
                    p=load_proposal(completion.text.strip());r=validate(p);key=_record_key(r)
                    rendered=tok.apply_chat_template([{'role':'system','content':r['system']},
                        {'role':'user','content':r['user']}],tokenize=True,add_generation_prompt=True,**chat_template_kwargs())
                    if len(rendered)>int(os.getenv('SKILL_SP_MAX_PROMPT_LENGTH','8192')):
                        raise ValueError('training_prompt_too_long')
                    target='<tool_call>'+json.dumps(p['answer'],ensure_ascii=False,sort_keys=True,separators=(',',':'))+'</tool_call>'
                    if len(tok.encode(target,add_special_tokens=False))+1>int(os.getenv('SKILL_SP_MAX_RESPONSE_LENGTH','8192')):
                        raise ValueError('training_target_too_long')
                    if key in seen:raise ValueError('duplicate_prompt')
                    seen.add(key);r.update(qer_model=args.model,qer_round=args.round,qer_raw_index=i,qer_seed=args.seed)
                    records.append(r);entry.update(accepted=True,capability=r['capability'])
                except (ValueError,TypeError,KeyError,StopIteration) as exc:
                    rejections[str(exc)[:100]]+=1;entry.update(accepted=False,rejection=str(exc))
                raw.append(entry)
            dump(args.output,records);dump(args.output+'.raw.json',raw)
            dump(args.output+'.report.json',{'generated':len(raw),'accepted':len(records),'rejected':dict(rejections),
                'qer_model':args.model,'round':args.round,'generation_constraint':os.getenv('SKILL_SP_QER_RETENTION_GENERATION','free_v1')+'_json_shape',
                'no_template_fallback':True,'context_path':getattr(args,'context',''),
                'capability_counts':dict(Counter(r['capability'] for r in records)),
                'tool_counts':dict(Counter(len(r['qer_proposal']['tools']) for r in records)),
                'binding_counts':dict(Counter(len(r['qer_proposal']['request']['bindings']) for r in records))})
            print(f'FREE_QER_PROPOSALS generated={len(raw)} verified={len(records)} rejected={dict(rejections)}',flush=True)
    finally:
        shutdown_vllm_model(llm)
