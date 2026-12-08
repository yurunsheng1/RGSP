"""Run-scoped Feishu milestones and release only this run's training Job on success."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from evaluation.zebra_checkpoint import atomic_json


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()


def expected_evaluations(run):
    protocol=read(Path(run)/'PROTOCOL.json') if (Path(run)/'PROTOCOL.json').exists() else {}
    baseline=protocol.get('initial_evaluation',{}).get('enabled',True)
    return tuple((['Base'] if baseline else [])+[f'S{i}' for i in range(1,6)])


def asynchronous_evaluation(run, allocation):
    config=Path(run)/'audit/EVALUATION_CONFIG.json'
    if config.exists():return bool(read(config)['async'])
    return allocation.get('async_evaluation',True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--allocation',type=Path,required=True)
    parser.add_argument('--model-label',default='Qwen3-8B')
    parser.add_argument('--solver-max-steps',type=int,default=15)
    args=parser.parse_args()
    label=args.model_label
    args.control.mkdir(parents=True,exist_ok=True)
    state_path=args.control/'notifications.json'
    state=read(state_path) if state_path.exists() else {'sent':{},'errors':[]}
    allocation=read(args.allocation)
    job,namespace=allocation['job'],allocation['namespace']
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    def notify(key,text):
        if key in state['sent']:return True
        try:
            subprocess.run([sys.executable,str(ROOT/'scripts/runtime/notify_feishu.py'),text],env=env,check=True,timeout=80)
        except Exception as exc:
            state['errors']=(state['errors']+[{'utc':now(),'event':key,'error':str(exc)}])[-30:]
            atomic_json(state_path,state)
            return False
        state['sent'][key]={'utc':now(),'message':text}
        atomic_json(state_path,state)
        return True
    while True:
        try:
            status=read(args.run/'STATUS.json') if (args.run/'STATUS.json').exists() else {}
            asynchronous=asynchronous_evaluation(args.run,allocation)
            evaluation_label='异步8卡评测' if asynchronous else '同节点同步8卡评测'
            if (args.control/'launch.json').exists():
                notify('started',f'{label} 正式训练已启动。\n节点：{allocation["node"]}\nQuestioner TP=1；{evaluation_label}；Solver首批200道、不足时动态补采/112+16更新批，单遍池，上限{args.solver_max_steps}步。\n目录：{args.run}')
            for receipt_path in sorted((args.run/'audit').glob('*_EVAL_ACCEPTANCE.json')):
                receipt=read(receipt_path);name=receipt['name']
                summary=read(args.run/'Skill-SP/evaluation'/receipt['model'].replace('/','_')/'accuracy_zebra_logic.json')
                lines=[f'{label} {name} evaluation 已结束',f'Overall: {receipt["grid_acc_pct"]:.2f}%']
                for bucket in ('Small','Medium','Large','X-Large'):
                    lines.append(f'{bucket}: {summary["complexity_breakdown"][bucket]["grid_accuracy"]:.2f}%')
                notify('eval:'+name,'\n'.join(lines))
            for i in range(1,6):
                if (args.run/'audit'/f'round{i}_TRAINING_COMPLETE.json').exists():
                    evaluation_note='evaluation 独立异步运行，完成后另行通知。' if asynchronous else 'evaluation 在同一节点同步执行，评估完成后才进入下一轮；完成后另行通知。'
                    notify(f'iteration:{i}',f'{label} 第 {i} 次 RSI 迭代的 Q/S 训练已结束，{evaluation_note}')
            if status.get('phase')=='failed':
                notify('failed:'+status.get('utc',''),f'{label} 训练异常中止。\n阶段：{status.get("phase")}，第{status.get("current_round")}轮\n原因：{status.get("error")}\n节点保留以便修复。日志：{args.run}/coordinator.log')
            if status.get('phase')=='finished':
                finalize=args.run/'FINALIZE_STATUS.json'
                if not finalize.exists() or read(finalize).get('returncode')!=0:
                    raise RuntimeError('Waiting for final successful completion receipt')
                exit_receipt=args.control/'exit.json'
                if not exit_receipt.exists() or read(exit_receipt)['returncode']!=0:
                    raise RuntimeError('Waiting for the training launcher to exit successfully')
                if not all((args.run/'audit'/f'{n}_EVAL_ACCEPTANCE.json').exists() for n in expected_evaluations(args.run)):
                    raise RuntimeError('Completion awaits all evaluation receipts')
                notify('finished',f'{label} 五轮 RSI 训练及全部 evaluation 已完成，正在释放训练计算资源。')
                # Exact owned allocation only; existing experiments are out of scope.
                if not (args.control/'resources_released.json').exists():
                    result=subprocess.run(['kubectl','delete','job,configmap,service',job,'-n',namespace,'--ignore-not-found=true','--cascade=foreground','--wait=true','--timeout=120s'],capture_output=True,text=True,timeout=150)
                    if result.returncode and 'NotFound' not in result.stderr:raise RuntimeError(result.stderr)
                pods=subprocess.run(['kubectl','get','pods','-n',namespace,'-l',f'job-name={job}','-o','json'],capture_output=True,text=True,check=True,timeout=30)
                if json.loads(pods.stdout)['items']:raise RuntimeError('Training pods not yet removed')
                atomic_json(args.control/'resources_released.json',{'job':job,'namespace':namespace,'utc':now(),'released':True})
                release_note='异步评测节点由各评测任务结束后自动释放。' if asynchronous else '同步评估均已完成，没有额外评测节点。'
                notify('released',f'训练计算资源已释放：{job}（{allocation["node"]}）。{release_note}')
                required={'finished','released',*[f'eval:{n}' for n in expected_evaluations(args.run)],*[f'iteration:{i}' for i in range(1,6)]}
                if required.issubset(state['sent']):return
                time.sleep(20)
                continue
            pods=subprocess.run(['kubectl','get','pods','-n',namespace,'-l',f'job-name={job}','-o','json'],capture_output=True,text=True,timeout=30)
            if not pods.returncode and (not json.loads(pods.stdout)['items'] or any(p['status']['phase'] in ('Failed','Succeeded') for p in json.loads(pods.stdout)['items'])):
                notify('allocation_lost',f'{label} 训练计算作业已终止或消失：{job}。\n目录：{args.run}')
            exit_path=args.control/'exit.json'
            if exit_path.exists() and read(exit_path)['returncode']:
                notify('exit:'+read(exit_path)['utc'],f'{label} 训练进程异常退出，退出码 {read(exit_path)["returncode"]}；节点保留。\n目录：{args.run}')
            if (args.control/'launch.json').exists() and not exit_path.exists() and not pods.returncode:
                running=[p for p in json.loads(pods.stdout)['items'] if p['status']['phase']=='Running']
                if running:
                    launch=read(args.control/'launch.json')
                    live=subprocess.run(['kubectl','exec','-n',namespace,running[0]['metadata']['name'],
                        '--','kill','-0',str(launch['pid'])],capture_output=True,text=True,timeout=30)
                    if live.returncode and 'No such process' in live.stderr:
                        notify('process_lost:'+launch['utc'],f'{label} 训练进程已消失，节点仍保留。\n目录：{args.run}')
            atomic_json(args.control/'monitor_heartbeat.json',{'utc':now(),'pid':os.getpid(),'phase':status.get('phase')})
        except Exception as exc:
            state['errors']=(state['errors']+[{'utc':now(),'error':str(exc)}])[-30:]
            atomic_json(state_path,state)
            print(str(exc),flush=True)
        time.sleep(20)


if __name__=='__main__':main()
