"""Refresh an open-label bank using prior retention feedback and current skills."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .retention import _record_key
from .qer_retention import dump, digest, select, generation_mode, assert_record_mode
from .qer_retention_free import select_bank


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(action, *args):
    subprocess.run([sys.executable,'-m','skill_library.qer_retention',action,*map(str,args)],check=True)


def build_context(previous_evidence, skills, round_index):
    def compact(record):
        p=record['qer_proposal']
        return {'capability':record['capability'],'tools':[t['name'] for t in p['tools']],
                'request':p['request'],'observation':p['observation'],'answer':p['answer']}
    forgotten=[e for e in previous_evidence if not e['known']]
    forgotten.sort(key=lambda e:digest(e['record']['qer_proposal']))
    skills=sorted(skills,key=lambda s:(s.get('added_iteration',0),s.get('id','')),reverse=True)
    return {'round':round_index,
        'purpose':'Preserve already demonstrated abilities while covering newly represented structures. Use feedback for skill choice, not as tasks to copy.',
        'prior_bank_capabilities':dict(Counter(e['record']['capability'] for e in previous_evidence)),
        'forgotten_previous_count':len(forgotten),
        'forgotten_examples':[{'task':compact(e['record']),'solver_response':e['response'][:600]} for e in forgotten[:3]],
        'known_bank_examples':[compact(e['record']) for e in previous_evidence if e['known']][:2],
        'current_skill_summaries':[{'name':s.get('name'),'description':s.get('description','')[:220],
                                    'rules':s.get('solver_rules',s.get('reference',''))[:260],
                                    'added_iteration':s.get('added_iteration',0)} for s in skills[:10]],
        'content_origin':'current experiment synthetic training only; no evaluation examples'}


def maintain(a):
    if generation_mode()!='general_v2':
        raise ValueError('General API-Bank maintenance requires general_v2 mode')
    output=Path(a.output); candidates=Path(a.output+'.candidates.json')
    probe=Path(a.output+'.parent_probe.json'); previous=read(a.previous) if a.previous else []
    assert_record_mode(previous)
    old_keys={_record_key(r) for r in previous}
    if (os.getenv('SKILL_SP_REUSE_PREPARED_SOLVER_DATA')=='1' or os.getenv('SKILL_SP_CONTINUE_ACQUISITION')=='1') and output.exists():
        bank=read(output); report=read(str(output)+'.report.json')
        assert_record_mode(bank)
        if report.get('retention_generation')!=generation_mode():
            raise ValueError('Saved bank generation mode does not match this experiment')
        assert all(_record_key(r) in old_keys or (r['qer_model']==a.qer and r['qer_round']==a.round) for r in bank)
        assert all(r['retention_solver_model']==a.solver for r in bank)
        run('check','--input',output,'--size',a.size,'--api-bank',os.environ['API_BANK_DATA_DIR'],
            *(['--plastic-pool',a.plastic] if a.plastic else []))
        if a.plastic: report['plastic_sha256']=sha(a.plastic)
        dump(str(output)+'.report.json',report)
        print('REUSE_ACCEPTED_FREE_QER_BANK',len(bank),flush=True)
        return
    prior_probe=Path(a.output+'.previous_probe.json')
    if previous:
        run('probe','--model',a.solver,'--input',a.previous,'--output',prior_probe,
            '--api-bank',os.environ['API_BANK_DATA_DIR'],*(['--plastic-pool',a.plastic] if a.plastic else []))
        previous_evidence=read(prior_probe)
    else:
        previous_evidence=[];dump(prior_probe,[])
    library=os.environ.get('SKILL_SP_LIBRARY_PATH')
    skills=read(library) if library and Path(library).exists() else []
    context_path=Path(a.output+'.generation_context.json')
    if context_path.exists():
        saved_context=read(context_path)
        if (saved_context['round']!=a.round or saved_context.get('qer_model')!=a.qer
                or saved_context.get('solver_parent')!=a.solver):
            raise ValueError('Saved retention generation context has different lineage')
    else:
        context=build_context(previous_evidence,skills,a.round)
        context.update(qer_model=a.qer,solver_parent=a.solver)
        dump(context_path,context)
    records=[];evidence=list(previous_evidence);reports=[]
    max_waves=int(os.getenv('SKILL_SP_QER_MAX_SUPPLEMENTS','16'))+1
    for wave in range(max_waves):
        count=int(os.getenv('SKILL_SP_QER_RETENTION_PROPOSALS','768')) if wave==0 else max(96,3*deficit)
        cp=Path(a.output+f'.free_wave_{wave}.candidates.json')
        pp=Path(a.output+f'.free_wave_{wave}.parent_probe.json')
        if not (cp.exists() and Path(str(cp)+'.report.json').exists()):
            run('propose','--model',a.qer,'--output',cp,'--count',count,
                '--round',a.round,'--seed',a.round*1000+wave+21,'--context',context_path)
        else:
            prior_report=read(str(cp)+'.report.json')
            assert prior_report['qer_model']==a.qer and prior_report['round']==a.round, 'cached wave lineage'
            assert prior_report['generation_constraint']=='general_v2_json_shape', 'cached wave mode'
            assert_record_mode(read(cp))
            print('REUSE_VERIFIED_GENERAL_WAVE',wave,flush=True)
        run('probe','--model',a.solver,'--input',cp,'--output',pp,
            '--api-bank',os.environ['API_BANK_DATA_DIR'],*(['--plastic-pool',a.plastic] if a.plastic else []))
        fresh=read(cp); seen={_record_key(r) for r in records}
        assert_record_mode(fresh)
        assert all(r['qer_model']==a.qer and r['qer_round']==a.round for r in fresh), 'proposal lineage'
        scored=read(pp)
        assert all(e['solver_model']==a.solver for e in scored), 'probe lineage'
        records.extend(r for r in fresh if _record_key(r) not in seen)
        evidence=list({_record_key(e['record']):e for e in evidence+scored}.values())
        rr=read(str(cp)+'.report.json');reports.append(rr)
        dump(candidates,records);dump(probe,evidence)
        dump(str(candidates)+'.report.json',{'generated':sum(r['generated'] for r in reports),
             'accepted':len(records),'qer_model':a.qer,'round':a.round,
             'no_template_fallback':True,'generation_constraint':os.getenv('SKILL_SP_QER_RETENTION_GENERATION','free_v1')+'_json_shape',
             'context_sha256':sha(context_path),'wave_reports':reports})
        eligible=[e for e in evidence if e['known'] or _record_key(e['record']) in old_keys]
        deficit=max(0,a.size-len(eligible))
        if deficit:
            print('FREE_QER_SUPPLEMENT needed',deficit,flush=True)
            continue
        bank=select_bank(evidence,a.size,a.round,previous)
        assert len(bank)==a.size
        dump(str(probe)+'.report.json',{'scored':len(evidence),'known':sum(e['known'] for e in evidence),
             'benchmark_content_shown_to_qer':False,'prior_probe':str(prior_probe)})
        args=type('SelectionArgs',(),dict(input=str(probe),output=str(output),previous=a.previous or '',
                                       size=a.size,round=a.round))()
        select(args)
        report=read(str(output)+'.report.json')
        report.update(generation=generation_mode(),retention_generation=generation_mode(),family_quotas=False,
            actual_proposals_generated=sum(r['generated'] for r in reports),
            initial_proposals_generated=reports[0]['generated'],targeted_supplements=reports[1:],
            initial_proposal_report=reports[0],generation_context_path=str(context_path),
            generation_context_sha256=sha(context_path),
            previous_anchors_reprobed=len(previous_evidence),
            forgotten_feedback_count=sum(not e['known'] for e in previous_evidence),
            tool_counts=dict(Counter(len(r['qer_proposal']['tools']) for r in bank)),
            binding_counts=dict(Counter(len(r['qer_proposal']['request']['bindings']) for r in bank)),
            proposal_shortfall_policy='fresh open Qer proposals, no family quotas or fabricated fallback',
            plastic_sha256=sha(a.plastic) if a.plastic else None)
        dump(str(output)+'.report.json',report)
        run('check','--input',output,'--size',a.size,'--api-bank',os.environ['API_BANK_DATA_DIR'],
            *(['--plastic-pool',a.plastic] if a.plastic else []))
        return
    raise RuntimeError('free retention bank insufficient known anchors after proposal limit; no fallback')
