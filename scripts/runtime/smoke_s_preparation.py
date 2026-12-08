"""Real-model small S preparation check; no RSI iteration or benchmark evaluation."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    output=Path(sys.argv[1]).resolve()
    output.mkdir(parents=True,exist_ok=True)
    base='/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
    qer=ROOT/'runs/zebra_qwen3_8b_projection_20261014/Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1/global_step_3/actor/huggingface'
    os.environ.update(SKILL_SP_OUTPUT_DIR=str(output),QWEN3_4B_MODEL_PATH=base,
        LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(ROOT/'benchmarks/ZebraLogicBench-private/grid_mode'))
    env=runpy.run_path(str(ROOT/'experiment_orchestration/zebra/run_full.py'))['E']
    env.update(SKILL_SP_MAX_MODEL_LEN='20480',SKILL_SP_MAX_NUM_BATCHED_TOKENS='20480',
               LOGICAL_SKILL_SP_COMPILE_WORKERS='8',PYTHONUNBUFFERED='1')
    os.environ.update(env)
    from logical_reasoning.skills import ensure_logical_skill_library
    library=ensure_logical_skill_library(env['LOGICAL_SKILL_SP_LIBRARY_PATH'])
    cmd=[sys.executable,'-u','-m','logical_reasoning.prepare_solver','--qer',str(qer),'--solver',base,
         '--name','s_smoke','--library',str(library),'--dataset',env['LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH'],
         '--round','1','--samples-per-shard','4','--plastic-size','16','--max-tokens','4096',
         '--induction-target','1','--induction-max-samples','8','--induction-wave','8',
         '--proposals','96','--retention-size','6']
    result=subprocess.run(cmd,cwd=ROOT,env=env)
    if result.returncode:raise SystemExit(result.returncode)
    receipt=json.loads((Path(env['STORAGE_PATH'])/'generated_question/s_smoke_preparation.json').read_text())
    (output/'smoke_preparation_passed.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('REAL_MODEL_S_PREPARATION_SMOKE_PASSED',flush=True)


if __name__=='__main__':main()
