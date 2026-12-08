"""Launch the approved fresh experiment only after the recorded smoke gates pass."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',type=Path,required=True)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    for filename in ('smoke_preparation_passed.json','smoke_solver_passed.json','smoke_compile_passed.json'):
        if not (args.smoke/filename).is_file():raise RuntimeError(f'Missing smoke acceptance: {filename}')
    q=json.loads((args.smoke/'questioner/status.json').read_text())
    if q['phase']!='complete' or any(case['phase']!='complete' for case in q['cases']):
        raise RuntimeError('Questioner reward smoke has not passed')
    unit=json.loads((args.smoke/'unit_tests.json').read_text())
    if not unit['passed']:raise RuntimeError('Unit/regression smoke gates have not passed')
    solver=json.loads((args.smoke/'smoke_solver_passed.json').read_text())
    metrics=solver['metrics']
    if metrics['actor/retention_projection_enabled']!=1 or abs(metrics['actor/kl_coef']-.01)>1e-9:
        raise RuntimeError('Solver smoke did not exercise the configured projection and KL')
    env=os.environ.copy()
    env.update(ZEBRA_EVAL_ASYNC='true',LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP='1',
        LOGICAL_SKILL_SP_PARALLEL_PREPARE='1',LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS='1',
        LOGICAL_SKILL_SP_SOLVER_DISPATCH_BATCH_SIZE='0',KUBE_USER_NAMESPACE='user-sxzhuang',
        KUEUE_USER_QUEUE='user-queue-sxzhuang')
    # Keep the existing Q GPU-sharing default; this experiment changes S and TP,
    # not the optional reward-server borrowing feature.
    base='/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
    cmd=['bash',str(ROOT/'scripts/runtime/start_zebra_qwen8b.sh'),str(args.control.resolve()),
        str(args.run.resolve()),base,str(ROOT/'benchmarks/ZebraLogicBench-private/grid_mode')]
    args.control.mkdir(parents=True,exist_ok=True)
    direct={k:v for k,v in env.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    subprocess.run([sys.executable,str(ROOT/'scripts/runtime/notify_feishu.py'),
        f'S阶段改造 smoke test 全部通过。\n{unit["tests"]}项单元/回归测试通过；真实8卡出题/编译/induction/retention链路通过；Solver真实1步更新、checkpoint及模型合并通过；Questioner TP=1并行编译reward通过。\n保留node022，接下来启动正式Qwen3-8B训练，异步evaluation。'],
        env=direct,check=True,timeout=80)
    (args.control/'smoke_complete.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
        'smoke':str(args.smoke.resolve()),'tests':unit['tests'],'notified':True},indent=2)+'\n')
    with (args.control/'launcher.log').open('a') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'pid':process.pid,'command':cmd}),flush=True)


if __name__=='__main__':main()
