"""Qer-authored compositional retention with independent executable labels.

Only data transformations below are executed; no Python or external tools run.
The solver sees original observations and English rules, never resolved labels.
"""
from copy import deepcopy
from decimal import Decimal
import json
import math
from . import qer_retention_free as free

VERSION = 'general_v2'
OPS = ('filter_eq', 'sort_asc', 'sort_desc', 'first', 'last', 'get',
       'sum', 'count', 'add', 'subtract', 'multiply', 'join')


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError('rule_requires_finite_number')
    return Decimal(str(x))


def numeric_result(x):
    if not x.is_finite() or abs(x) > Decimal('1e15'):
        raise ValueError('rule_numeric_limit')
    return int(x) if x == x.to_integral_value() else float(x)


def execute_rule(observation, binding):
    if isinstance(binding, str):
        return free.resolve(observation, binding), 'use the exact value at observation JSON pointer '+json.dumps(binding)
    if not isinstance(binding, dict) or set(binding) != {'source', 'steps'}:
        raise ValueError('rule_fields')
    value = free.resolve(observation, binding['source'])
    steps = binding['steps']
    if not isinstance(steps, list) or not 1 <= len(steps) <= 6:
        raise ValueError('rule_step_limit')
    instructions = ['start with the value at observation JSON pointer '+json.dumps(binding['source'])]
    from .qer_retention import digest
    for s in steps:
        if not isinstance(s, dict) or set(s) != {'op', 'key', 'value'} or s['op'] not in OPS or not isinstance(s['key'], str):
            raise ValueError('rule_step_fields')
        op, key, arg = s['op'], s['key'], s['value']
        free.json_value(arg)
        keyed = op in ('filter_eq', 'sort_asc', 'sort_desc', 'get')
        valued = op in ('filter_eq', 'add', 'subtract', 'multiply', 'join')
        if (not keyed and key != '') or (not valued and arg is not None):
            raise ValueError('unused_rule_fields')
        if op == 'get':
            if not isinstance(value, dict) or key not in value: raise ValueError('rule_missing_field')
            value = value[key]; instructions.append('take the field '+json.dumps(key))
        elif op == 'filter_eq':
            if not isinstance(value, list) or not all(isinstance(v,dict) and key in v for v in value): raise ValueError('rule_filter_input')
            value = [v for v in value if digest(v[key]) == digest(arg)]
            instructions.append('keep only records whose field '+json.dumps(key)+' equals the typed JSON value '+json.dumps(arg))
        elif op in ('sort_asc', 'sort_desc'):
            if not isinstance(value,list) or not value or not all(isinstance(v,dict) and key in v for v in value): raise ValueError('rule_sort_input')
            keys = [v[key] for v in value]
            if not (all(type(v) is str for v in keys) or all(type(v) in (int,float) for v in keys)): raise ValueError('rule_sort_type')
            if len({digest(v) for v in keys}) != len(keys) or len(set(keys)) != len(keys): raise ValueError('rule_sort_ties')
            value = sorted(value,key=lambda v:v[key],reverse=op=='sort_desc')
            instructions.append('sort by field '+json.dumps(key)+(' descending' if op=='sort_desc' else ' ascending'))
        elif op in ('first','last'):
            if not isinstance(value,list) or not value: raise ValueError('rule_empty_selection')
            value = value[0 if op=='first' else -1]; instructions.append('take the '+op+' item')
        elif op == 'count':
            if not isinstance(value,list): raise ValueError('rule_count_input')
            value=len(value); instructions.append('count the items')
        elif op == 'sum':
            if not isinstance(value,list) or not value: raise ValueError('rule_sum_input')
            value=numeric_result(sum((number(v) for v in value),Decimal(0))); instructions.append('sum the numeric items')
        elif op in ('add','subtract','multiply'):
            a,b=number(value),number(arg)
            value=numeric_result({'add':lambda:a+b,'subtract':lambda:a-b,'multiply':lambda:a*b}[op]())
            instructions.append(op+' '+json.dumps(arg)+(' from the current value' if op=='subtract' else ' with the current value'))
        elif op == 'join':
            if not isinstance(value,list) or not all(type(v) is str for v in value) or not isinstance(arg,str): raise ValueError('rule_join_input')
            value=arg.join(value); instructions.append('join the strings with separator '+json.dumps(arg))
        free.json_value(value)
    return value, '; then '.join(instructions)


def validate_proposal(p, family=None):
    from .qer_retention import digest
    if not isinstance(p,dict) or p.get('version')!=VERSION: raise ValueError('general_version')
    free.json_value(p)
    q=deepcopy(p);q['version']='free_v1'
    request=q.get('request',{})
    if not isinstance(request,dict) or set(request)!={'operation','inputs','bindings'} or not isinstance(request['inputs'],dict) or not isinstance(request['bindings'],dict): raise ValueError('request_fields')
    if set(request['inputs']) & set(request['bindings']): raise ValueError('ambiguous_binding')
    expected=dict(request['inputs']); rules={}
    for name,binding in request['bindings'].items():
        expected[name],rules[name]=execute_rule(q['observation'],binding)
    q['request']['inputs']=expected;q['request']['bindings']={}
    # Legacy verifier independently checks all tool/interface/type/answer fields.
    record=free.validate_proposal(q,family)
    user='**Dialogue Records History**\n'
    if p['observation']:user+='<obs>'+json.dumps(p['observation'],ensure_ascii=False)+'</obs>\n'
    user+='<user>I need to '+p['request']['operation']+'. '
    if p['request']['inputs']:user+='Use these explicit input values (JSON): '+json.dumps(p['request']['inputs'],ensure_ascii=False)+'. '
    for name,text in rules.items():user+='For parameter '+json.dumps(name)+', '+text+'. '
    user+='Apply the rules in their listed order. Use only the requested parameters.</user>\nMake the next tool call.'
    record.update(user=user,qer_proposal=p,qer_proposal_sha256=digest(p),retention_source='qer_general_generated_verified')
    return record


def proposal_json_schema():
    schema=free.proposal_json_schema()
    obj=lambda props:{'type':'object','properties':props,'required':list(props),'additionalProperties':False}
    primitive={'anyOf':[{'type':t} for t in ('string','integer','number','boolean','null')]}
    step=obj({'op':{'type':'string','enum':list(OPS)},'key':{'type':'string'},'value':primitive})
    binding={'anyOf':[{'type':'string'},obj({'source':{'type':'string'},'steps':{'type':'array','items':step,'minItems':1,'maxItems':6}})]}
    schema['properties']['version']['enum']=[VERSION]
    schema['properties']['request']['properties']['bindings']['additionalProperties']=binding
    schema['properties']={k:schema['properties'][k] for k in ('version','capability','observation','tools','request','answer')}
    return schema


def proposal_messages(index,context=None):
    spec = """Generate ONE synthetic retention task as JSON, version=general_v2. You author all content and its exact answer. No benchmark content.
Required fields: version, capability (lowercase snake_case ability label), tools, request, observation, answer.
Each tool: name (identifier), description, parameters (ARRAY of {name,type,required}). Types: string/integer/number/boolean/object/array. Choose 1-8 tools and at most 12 fields each.
request: {operation,inputs,bindings}. IMPORTANT: operation MUST COPY ONE TOOL DESCRIPTION EXACTLY, not a user story, tool name or workflow. answer.name MUST be that same tool's name. All answer parameter names must be declared by that tool.
inputs: explicit literal arguments. bindings: argument name -> observation pointer STRING or transformation OBJECT. An argument must occur in inputs OR bindings, never both. answer.parameters MUST EQUAL inputs plus evaluated bindings, with exact JSON types. Do not introduce values only in answer.
observation: JSON object of synthetic evidence. Pointers start at the observation root: /offers means observation["offers"], never /observation/offers. Every pointer must resolve.
A transformation binding is {source: observation pointer, steps: ARRAY of steps}. Each step has EXACTLY {op,key,value}. Apply sequentially:
filter_eq: list of objects -> keep rows whose key equals value (exact types).
sort_asc or sort_desc: list of objects -> sort by key, distinct sort values only; value=null.
first or last: nonempty list -> selected item; key="",value=null.
get: object -> value at key; value=null.
count: list -> length; key="",value=null.
sum: nonempty numeric list -> sum; key="",value=null.
add, subtract, multiply: number -> current op numeric value; key="". subtract=current-value.
join: string list -> joined string, value is separator; key="".
Limit 1-6 steps per binding. Empty key for keyless operations; null value for valueless operations.
Invent a useful capability to preserve; vary domains, tools, types and evidence. Prefer actual record selection, sorting, aggregation, arithmetic and composition rather than copying. No fixed capability families or quotas. Keep tasks compact (2-5 records), exact and unambiguous. No hidden tool execution. To author the sample, first invent the evidence and derivation binding, compute its result, then set the answer. Select a final tool that accepts that result as an argument. Do NOT invent a tool that is absent from tools. request.operation is only the matching tool description, never the derivation; derivations live in bindings.
Check every answer field against its explicit input or evaluated binding before returning. Output bare JSON only.
"""
    spec+='\nUse transformation binding objects for derived arguments. Direct values and pointers remain valid when they express a useful ability. Choose the task complexity yourself; no mandatory mix or family quotas. Do NOT put placeholder entries in inputs for fields in bindings. Inputs may be an empty object. Prefer one final action tool that accepts your computed result, not a tool that performs the computation itself. Evidence is serialized before the tools/request so all source pointers can refer to existing data.\n'
    demo={'version':'general_v2','capability':'select_eligible_lowest_cost',
      'observation':{'offers':[{'code':'OFF-31','open':True,'cost':8},{'code':'OFF-54','open':False,'cost':2},{'code':'OFF-76','open':True,'cost':5}]},
      'tools':[{'name':'ReserveOffer','description':'reserve an offer','parameters':[{'name':'code','type':'string','required':True}]}],
      'request':{'operation':'reserve an offer','inputs':{},'bindings':{'code':{'source':'/offers','steps':[{'op':'filter_eq','key':'open','value':True},{'op':'sort_asc','key':'cost','value':None},{'op':'first','key':'','value':None},{'op':'get','key':'code','value':None}]}}},
      'answer':{'name':'ReserveOffer','parameters':{'code':'OFF-76'}}}
    other={'version':'general_v2','capability':'aggregate_numeric_readings',
      'observation':{'deltas':[3,8,2]},
      'tools':[{'name':'StoreResult','description':'record a computed total','parameters':[{'name':'total','type':'integer','required':True},{'name':'unit','type':'string','required':True}]}],
      'request':{'operation':'record a computed total','inputs':{'unit':'points'},'bindings':{'total':{'source':'/deltas','steps':[{'op':'sum','key':'','value':None},{'op':'add','key':'','value':4}]}}},
      'answer':{'name':'StoreResult','parameters':{'total':17,'unit':'points'}}}
    spec+='Two illustrations of the serialization contract, not task families to copy: '+json.dumps(demo)+'\n'+json.dumps(other)+'\nChoose your own tasks, tools, capabilities, fields, evidence and rules; do not copy illustration names or constants.'
    user='Create a fresh task, independent sample '+str(index)+'. Include at least one meaningful transformation binding when possible. Remember: request.operation is copied verbatim from the chosen tool description; answer.name is the chosen tool name; transformed values belong in bindings, not literal inputs.'
    if context:user+='\nTraining-only feedback and current skills (guide ability choice; do not copy):\n'+json.dumps(context,ensure_ascii=False)
    return [{'role':'system','content':spec},{'role':'user','content':user}]


def structure(record):
    p=record['qer_proposal'];req=p['request'];target=next(t for t in p['tools'] if t['name']==p['answer']['name'])
    operations=tuple(sorted(tuple(s['op'] for s in b['steps']) for b in req['bindings'].values() if isinstance(b,dict)))
    # Capability names are Qer-authored; balance real structures, not fresh labels.
    return (len(p['tools']),len(req['bindings']),operations,
            tuple(sorted((v['type'],v['required']) for v in free.parameter_map(target).values())))
