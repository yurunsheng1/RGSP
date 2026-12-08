"""Check sequential/spawn compilation byte-for-byte on real generated outputs."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    from logical_reasoning.parallel_compile import compile_generated, ordered_map
    from question_generate.logical_question_generate import _stable_seed
    from types import SimpleNamespace
    output=Path(sys.argv[1])
    stem=output/'Skill-SP/generated_question/s_smoke'
    rows=json.loads(Path(str(stem)+'_raw.json').read_text())
    library=str(output/'Skill-SP/logical_skill_library/skills.json')
    config=SimpleNamespace(seed=1,save_name='s_smoke_supplement_1',suffix='0')
    jobs=[(r['raw'],True,library,'',_stable_seed(config,f'compile:{i}')) for i,r in enumerate(rows[:4])]
    serial=[compile_generated(j) for j in jobs]
    parallel=ordered_map(compile_generated,jobs)
    if json.dumps(serial,sort_keys=True)!=json.dumps(parallel,sort_keys=True):
        raise RuntimeError('CPU process pool changed deterministic compilation')
    (output/'smoke_compile_passed.json').write_text(json.dumps({'samples':len(jobs),'byte_equivalent':True})+'\n')
    print('COMPILE_EQUIVALENCE_PASSED',flush=True)


if __name__=='__main__':main()
