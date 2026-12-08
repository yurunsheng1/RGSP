"""Two finite 8-GPU Qwen3-8B evaluations, notifications, and exact-owned cleanup."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json
from evaluation.zebra_accuracy_table import complexity_bucket_for_size

MODEL = Path('/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
DATASET = ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'
YARN = {'rope_type': 'yarn', 'factor': 4.0, 'original_max_position_embeddings': 32768}


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def notify(directory, event, text):
    path = directory / 'notifications.json'
    state = load(path, {'sent': {}, 'errors': []})
    if event in state['sent']:
        return True
    direct = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    try:
        subprocess.run([sys.executable, str(ROOT / 'scripts/runtime/notify_feishu.py'), text],
                       env=direct, check=True, timeout=80, capture_output=True, text=True)
        state['sent'][event] = {'utc': now(), 'message': text}
    except Exception as exc:
        state['errors'] = (state['errors'] + [{'event': event, 'utc': now(), 'error': str(exc)}])[-30:]
    atomic_json(path, state)
    return event in state['sent']


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values)-1, max(0, int((len(values)-1)*q)))]


def analyze(directory):
    result = directory / 'storage/evaluation' / str(MODEL).replace('/', '_')
    rows = json.loads((result / 'results_zebra_logic.json').read_text())[:-1]
    summary = load(result / 'accuracy_zebra_logic.json')
    if len(rows) != 1000 or sum(len(r['responses']) for r in rows) != 8000:
        raise ValueError('Full evaluation must contain 1000 puzzles and 8000 completions')
    report = {'utc': now(), 'summary': summary, 'results': str(result / 'results_zebra_logic.json'),
              'budget_curve_definition': 'Final correct completions within budget / all completions; '
                                         'a length-coverage proxy, not a fresh decoding experiment', 'buckets': {}}
    for bucket in ('Small', 'Medium', 'Large', 'X-Large'):
        part = [r for r in rows if complexity_bucket_for_size(r['size']) == bucket]
        observations = []
        for row in part:
            details = row['generation_details']
            if len(details) != 8 or len(row['responses']) != 8:
                raise ValueError('Missing original per-completion generation details')
            for text, detail, score in zip(row['responses'], details, row['sample_scores']):
                observations.append((text, detail, score['full_puzzle'] > .5))
        stopped = [d['output_tokens'] for _, d, _ in observations if d['finish_reason'] == 'stop']
        correct_lengths = [d['output_tokens'] for _, d, c in observations if c]
        counts = {reason: sum(d['finish_reason'] == reason for _, d, _ in observations)
                  for reason in ('stop', 'length', 'abort')}
        report['buckets'][bucket] = {
            'puzzles': len(part), 'responses': len(observations), 'finish_reasons': counts,
            'grid_accuracy_pct': 100*sum(c for _, _, c in observations)/len(observations),
            'unfinished_thinking': sum('<think>' in text and '</think>' not in text
                                       for text, _, _ in observations),
            'normal_stop_output_tokens': {str(q): percentile(stopped, q) for q in (.5, .9, .95, .99, 1.)},
            'correct_output_tokens': {str(q): percentile(correct_lengths, q) for q in (.5, .9, .95, .99, 1.)},
            'budget_curve': {str(budget): {
                'normal_stop_within_budget': sum(d['finish_reason']=='stop' and d['output_tokens']<=budget
                                               for _, d, _ in observations),
                'correct_within_budget': sum(c and d['output_tokens']<=budget for _, d, c in observations),
                'correct_within_budget_pct': 100*sum(c and d['output_tokens']<=budget
                                                   for _, d, c in observations)/len(observations)}
                for budget in (12288, 16384, 24576, 32768, 38912, 49152, 65536, 98304, 131072)}}
    atomic_json(directory / 'length_analysis.json', report)
    return report


def environment(directory, thinking):
    # Reuse the proven project's inference runtime, not another repository.
    env = dict(os.environ)
    env.update(KUBECONFIG=os.getenv('KUBECONFIG', '/etc/kubeconfig'),
               KUBE_USER_NAMESPACE='user-sxzhuang', KUEUE_USER_QUEUE='user-queue-sxzhuang',
               PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'], PYTHONPATH=str(ROOT),
               LD_PRELOAD=str(ROOT/'vendor/nccl-2.27.7/lib/libnccl.so.2'),
               NCCL_P2P_DISABLE='1', HF_HUB_CACHE='/data/hf/hub', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', MALLOC_ARENA_MAX='1', VLLM_DEEP_GEMM_WARMUP='skip',
               VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
               STORAGE_PATH=str(directory/'storage'), SKILL_SP_TRUST_REMOTE_CODE='0',
               SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT='1', SKILL_SP_MAX_NUM_BATCHED_TOKENS='4096',
               SKILL_SP_MAX_MODEL_LEN='131072' if thinking else '20480',
               LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(DATASET),
               LOGICAL_SKILL_SP_BENCHMARK_THINKING='true' if thinking else 'false',
               LOGICAL_SKILL_SP_BENCHMARK_OUTPUT_DETAILS='1',
               LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS='131072' if thinking else '12288',
               LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES='8', LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE='1',
               LOGICAL_SKILL_SP_BENCHMARK_TOP_P='1', LOGICAL_SKILL_SP_BENCHMARK_TOP_K='40',
               LOGICAL_SKILL_SP_BENCHMARK_SEED='0', LOGICAL_SKILL_SP_BENCHMARK_MAX_NUM_SEQS='16')
    env.pop('LOGICAL_SKILL_SP_BENCHMARK_ROPE_SCALING', None)
    if thinking:
        env['LOGICAL_SKILL_SP_BENCHMARK_ROPE_SCALING'] = json.dumps(YARN)
    return env


def monitor(root):
    children = {}
    terminal = set()
    def interrupt(signum, frame):
        raise SystemExit(128+signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt)
    atomic_json(root/'monitor.json', {'pid': os.getpid(), 'started': now(), 'phase': 'starting'})
    try:
        for name, thinking in (('reasoning_on', True), ('reasoning_off', False)):
            directory = root/name
            directory.mkdir(parents=True, exist_ok=True)
            with (directory/'controller.log').open('a') as log:
                child = subprocess.Popen([sys.executable, '-u', '-m', 'evaluation.zebra_cluster',
                    '--model', str(MODEL), '--directory', str(directory/'allocation'),
                    '--timeout', '172800', '--queue-timeout', '172800'], cwd=ROOT,
                    env=environment(directory, thinking), stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            children[name] = child
            atomic_json(directory/'controller.json', {'pid': child.pid, 'utc': now()})
        while len(terminal) < len(children):
            heartbeat = {}
            for name, child in children.items():
                directory = root/name
                status = load(directory/'allocation/status.json', {'phase': 'initializing'})
                heartbeat[name] = status
                if status['phase'] == 'running':
                    notify(root, 'running:'+name, f'Qwen3-8B ZebraLogic {name} 已开始运行。\n'
                           f'8 卡并行，1000 题，每题 8 次。作业：{status["job"]}')
                if name in terminal or child.poll() is None:
                    continue
                if child.returncode == 0 and status.get('resources_released'):
                    try:
                        report = analyze(directory)
                        s = report['summary']
                        lines = [f'Qwen3-8B ZebraLogic {name} evaluation 已完成',
                                 f'Overall: {s["grid_accuracy"]:.2f}%']
                        for bucket in ('Small', 'Medium', 'Large', 'X-Large'):
                            b = report['buckets'][bucket]
                            lines.append(f'{bucket}: {b["grid_accuracy_pct"]:.2f}%')
                        xl = report['buckets']['X-Large']
                        lines.extend([f'X-Large 长度触顶：{xl["finish_reasons"]["length"]}/{xl["responses"]}',
                                      '本组计算节点已释放。', f'结果：{directory}/length_analysis.json'])
                        if notify(root, 'completed:'+name, '\n'.join(lines)):
                            terminal.add(name)
                    except Exception as exc:
                        notify(root, 'analysis_failed:'+name, f'Qwen3-8B {name} 评测后处理失败：{exc}\n目录：{directory}')
                        atomic_json(directory/'analysis_error.json', {'error':str(exc), 'utc':now()})
                        terminal.add(name)
                else:
                    message = (f'Qwen3-8B ZebraLogic {name} evaluation 异常退出。\n'
                               f'原因：{status.get("error", child.returncode)}\n'
                               f'资源释放：{status.get("resources_released", False)}\n日志：{directory}/controller.log')
                    if notify(root, 'failed:'+name, message):
                        terminal.add(name)
            atomic_json(root/'monitor.json', {'pid':os.getpid(), 'utc':now(), 'phase':'monitoring',
                                            'evaluations':heartbeat, 'terminal':sorted(terminal)})
            if len(terminal) < len(children):
                time.sleep(20)
        atomic_json(root/'comparison.json', {name: load(root/name/'length_analysis.json') for name in children})
        notify(root, 'all_finished', f'Qwen3-8B reasoning 开启/关闭两组 ZebraLogic 任务均已结束。\n'
               f'请查看各组状态与结果：{root}\n成功完成的节点已自动释放，异常情况已单独通知。')
        atomic_json(root/'monitor.json', {'pid':os.getpid(), 'utc':now(), 'phase':'finished',
                                        'terminal':sorted(terminal)})
    finally:
        for child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children.values():
            if child.poll() is None:
                child.wait(timeout=210)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--monitor', action='store_true')
    args=parser.parse_args()
    root=args.run.resolve()
    if args.monitor:
        monitor(root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose a fresh evaluation directory')
    from logical_reasoning.benchmark import load_zebra_samples
    samples=load_zebra_samples(str(DATASET), require_answers=True)
    if len(samples)!=1000:
        raise ValueError('Expected the same 1000-puzzle ZebraLogic benchmark')
    if not (MODEL/'config.json').exists():
        raise ValueError('Shared Qwen3-8B checkpoint missing')
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'PROTOCOL.json', {'utc':now(), 'model':str(MODEL), 'dataset':str(DATASET),
        'dataset_sha256':hashlib.sha256((DATASET/'test.jsonl').read_bytes()).hexdigest(),
        'puzzles':1000,'n':8,'temperature':1.,'top_p':1.,'top_k':40,'seed':0,'gpus_per_node':8,
        'reasoning_on':{'enable_thinking':True,'context':131072,'requested_output_limit':131072,
                        'effective_output_limit':'131072 minus actual prompt tokens','rope_scaling':YARN},
        'reasoning_off':{'enable_thinking':False,'context':20480,'output_limit':12288},
        'comparability_note':'Reasoning-on uses static YaRN; not solely an output-limit change.',
        'recorded':['output_tokens','prompt_tokens','max_tokens','finish_reason','stop_reason'],
        'source_sha256':{str(path):hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                         for path in (Path('evaluation/zebra_generate.py'),Path('evaluation/zebra_checkpoint.py'),
                                      Path('evaluation/zebra_parallel.py'),Path('logical_reasoning/grading.py'),
                                      Path('logical_reasoning/parsing.py'))},
        'cleanup':'Each finite Job exits and controller deletes exact owned manifest in finally; TTL fallback.'})
    if not notify(root,'submitted','准备申请两个 8-GPU 节点进行 Qwen3-8B ZebraLogic 对照评测。\n'
                  'Reasoning 开启：131072 总上下文（YaRN），输出预算扣除实际输入。\n'
                  'Reasoning 关闭：输出 12288。每组 1000 题×8 次。完成或异常均通知并释放资源。'):
        raise RuntimeError('Feishu notification preflight failed; no GPU resources requested')
    with (root/'monitor.log').open('a') as log:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(root),'--monitor'],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(root/'launcher.json',{'pid':child.pid,'utc':now()})
    print(json.dumps({'run':str(root),'monitor_pid':child.pid}),flush=True)


if __name__=='__main__':
    main()
