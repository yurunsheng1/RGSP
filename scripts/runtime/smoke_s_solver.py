"""One real Solver update with scaled group counts; production queue sizes have unit tests."""
import json
import math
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
    os.environ.update(SKILL_SP_OUTPUT_DIR=str(output),QWEN3_4B_MODEL_PATH=base,
        LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(ROOT/'benchmarks/ZebraLogicBench-private/grid_mode'))
    env=runpy.run_path(str(ROOT/'experiment_orchestration/zebra/run_full.py'))['E']
    env.update(SKILL_SP_DYNAMIC_SAMPLING='1',SKILL_SP_SOLVER_SINGLE_PASS='1',
        SKILL_SP_DYNAMIC_TARGET_GROUPS='16',SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG='0',
        SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES='0',SKILL_SP_SOLVER_REMOVED_PATH='',
        SKILL_SP_RUN_SEED='1',PYTHONUNBUFFERED='1')
    storage=Path(env['STORAGE_PATH'])
    source=ROOT/'runs/zebra_qwen3_8b_projection_20261014/Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1'
    pool=Path(str(source)+'_filtered.json')
    bank=Path(str(source)+'_retention.json')
    from datasets import Dataset, DatasetDict
    records=json.loads(pool.read_text())
    dataset=storage/'datasets/s_solver_smoke'
    if not dataset.exists():DatasetDict({'train':Dataset.from_list(records)}).save_to_disk(str(dataset))
    env['SKILL_SP_SOLVER_POOL_PATH']=str(pool)
    model_dir=storage/'models/s_solver_smoke'
    extra=env['SKILL_SP_TRAINER_EXTRA_ARGS'].split()
    cmd=[sys.executable,'-u','-m','verl.trainer.main','config=examples/config.yaml',
         f'data.train_files={dataset}@train',f'data.val_files={dataset}@train',
         f'data.retention_files={bank}','data.retention_batch_size=8','data.retention_target_format=logical',
         'data.rollout_batch_size=24','data.shuffle=false','data.max_prompt_length=8192',
         'data.max_response_length=12288','data.format_prompt=./examples/format_prompt/logical_solver.jinja',
         f'worker.actor.model.model_path={base}','worker.actor.global_batch_size=16',
         'worker.actor.micro_batch_size_per_device_for_update=1','worker.actor.micro_batch_size_per_device_for_experience=1',
         'worker.reward.reward_function=./examples/reward_function/logical_reasoning.py:compute_accuracy_score',
         'worker.rollout.n=5','worker.rollout.max_num_batched_tokens=20480',
         'algorithm.enable_solver_cagrad=true','algorithm.solver_gradient_method=retention_projection',
         'algorithm.cagrad_normalize_gradients=false','trainer.experiment_name=s_solver_smoke',
         f'trainer.save_checkpoint_path={model_dir}','trainer.total_epochs=1','trainer.max_steps=1',
         'trainer.save_freq=1','trainer.save_limit=1','trainer.val_before_train=false','trainer.val_freq=-1',
         *extra,'trainer.logger=[console,jsonl]']
    result=subprocess.run(cmd,cwd=ROOT,env=env)
    if result.returncode:raise SystemExit(result.returncode)
    outcome=json.loads((model_dir/'solver_outcome.json').read_text())
    if outcome['actual_steps']!=1:raise RuntimeError('Smoke must complete a real optimizer update, not zero-update success')
    rows=[json.loads(line) for line in (model_dir/'metrics.jsonl').read_text().splitlines()]
    if len(rows)!=1 or rows[0]['step']!=1:raise RuntimeError('Expected one real completed step')
    for key,value in rows[0].items():
        if isinstance(value,(int,float)) and not math.isfinite(value):raise RuntimeError(f'Nonfinite smoke metric: {key}')
    if rows[0].get('actor/retention_projection_enabled')!=1:
        raise RuntimeError('Retention projection did not run')
    if abs(rows[0].get('actor/kl_coef',0)-.01)>1e-9:
        raise RuntimeError('Incorrect Solver KL coefficient')
    state=model_dir/'global_step_1/single_pass.pt'
    if not state.exists():raise RuntimeError('Missing queue recovery checkpoint')
    subprocess.run([sys.executable,'scripts/model_merger.py','--local_dir',str(model_dir/'global_step_1/actor')],check=True,cwd=ROOT,env=env)
    from experiment_orchestration.zebra.checkpoint_artifacts import validate_hf_checkpoint
    artifacts=validate_hf_checkpoint(model_dir/'global_step_1/actor/huggingface')
    (output/'smoke_solver_passed.json').write_text(json.dumps({'test_group_counts':{'generation':24,'plastic':8,'retention':8,'n':5},'outcome':outcome,'metrics':rows[0],**artifacts},indent=2)+'\n')
    print('REAL_MODEL_SOLVER_SMOKE_PASSED',flush=True)


if __name__=='__main__':main()
