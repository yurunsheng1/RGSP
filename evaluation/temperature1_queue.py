"""Run requested comparison evaluations at an idle self-play batch boundary."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl, hashlib, json, os, subprocess, sys

SRC = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get('SKILL_SP_OUTPUT_DIR', str(SRC/'outputs/qwen-qer-maintained'))).resolve()
STORAGE = Path(os.environ.get('STORAGE_PATH', str(RUN/'Skill-SP'))).resolve()
OUT = RUN / 'temperature1'

def now():
    return datetime.now(timezone.utc).isoformat()

def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)

def replay(name, model):
    from tool_call.api_bank import load_api_bank_records
    from tool_call.grading import parse_tool_calls, tool_calls_equal
    folder = OUT / 'evaluation' / model.replace('/', '_')
    path = folder / 'results_api_bank.json'
    settings = json.loads((folder / 'accuracy_api_bank.json').read_text())
    assert settings['temperature'] == 1 and settings['num_samples'] == 8
    gold = {(x['level'], x['id']): x for x in load_api_bank_records(data_dir=str(SRC / 'benchmarks/API-Bank'))}
    rows = [x for x in json.loads(path.read_text()) if 'system' in x]
    seen = set(); correct = total = 0
    for x in rows:
        key = (x['level'], x['id']); assert key not in seen; seen.add(key)
        g = gold[key]
        assert x['system'] == g['system'] and x['user'] == g['user']
        assert tool_calls_equal(x['answer'], g['answer'])
        assert len(x['responses']) == 8
        scores = [int(any(tool_calls_equal(c, g['answer']) for c in parse_tool_calls(t))) for t in x['responses']]
        assert scores == x['sample_scores']
        correct += sum(scores); total += len(scores)
    assert seen == set(gold) and total == 4776
    assert correct == settings['correct'] and total == settings['total']
    receipt = dict(name=name, model=model, correct=correct, total=total,
                   acc_pct=100*correct/total, temperature=1, num_samples=8,
                   seed=0, max_tokens=8192, raw_scores_replayed=True,
                   path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), utc=now())
    write(OUT / (name + '_ACCEPTANCE.json'), receipt)
    return receipt

def evaluate(job):
    name, model, gpu = job
    env = os.environ.copy()
    env.update(STORAGE_PATH=str(OUT), CUDA_VISIBLE_DEVICES=str(gpu),
               VLLM_PORT=str(32000 + 100*gpu),
               SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT='0',
               VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
               VLLM_DEEP_GEMM_WARMUP='skip', VLLM_DISABLE_COMPILE_CACHE='1',
               SKILL_SP_VLLM_GPU_MEMORY_UTILIZATION='.85', SKILL_SP_TRUST_REMOTE_CODE='0')
    env.pop('SKILL_SP_VLLM_TENSOR_PARALLEL_SIZE', None)
    command = [sys.executable, '-m', 'evaluation.generate', '--model', model,
               '--dataset', 'api_bank', '--max_tokens', '8192',
               '--num_samples', '8', '--temperature', '1', '--seed', '0']
    with (OUT / (name + '.log')).open('a') as log:
        process = subprocess.Popen(command, cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(OUT / (name + '_PROCESS.json'), dict(pid=process.pid, gpu=gpu, command=command, utc=now()))
        try:
            rc = process.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise RuntimeError(f'{name} comparison evaluation exceeded 1800 seconds')
    if rc:
        raise RuntimeError(f'{name} comparison evaluation exit {rc}')
    receipt = replay(name, model)
    print(f'TEMPERATURE1_ACCEPTED {name} {receipt["acc_pct"]:.4f}%', flush=True)
    return receipt

def main():
    request = OUT / 'REQUEST.json'
    if not request.exists() or not json.loads(request.read_text()).get('enabled'):
        return
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        models = [('Base', os.environ['QWEN3_4B_MODEL_PATH'])]
        models += [(f'S{i}', str(STORAGE / f'models/qwen3-4b-ins_solver_v{i}/global_step_15/actor/huggingface')) for i in range(1, 6)]
        pending = [(n, m) for n, m in models
                   if (Path(m, 'model.safetensors').exists() or Path(m, 'model.safetensors.index.json').exists())
                   and not (OUT / (n + '_ACCEPTANCE.json')).exists()]
        if not pending:
            return
        usage = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
        free = [int(line.split(',')[0]) for line in usage.splitlines() if int(line.split(',')[1]) < 100]
        if len(free) < len(pending):
            print('TEMPERATURE1_DEFERRED insufficient free GPUs at boundary', flush=True)
            return
        phase_path = RUN / 'DETAIL_PHASE.json'
        prior_phase = json.loads(phase_path.read_text())
        write(phase_path, dict(phase='temperature1_comparison', utc=now()))
        write(OUT / 'STATUS.json', dict(phase='running', models=[n for n, _ in pending], utc=now()))
        print('TEMPERATURE1_COMPARISON_STARTED', [n for n, _ in pending], flush=True)
        try:
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                futures = [pool.submit(evaluate, (n, m, gpu)) for (n, m), gpu in zip(pending, free)]
                for future in futures:
                    future.result()
        finally:
            write(phase_path, prior_phase)
        curve = {n: json.loads((OUT / (n + '_ACCEPTANCE.json')).read_text()) for n, _ in models if (OUT / (n + '_ACCEPTANCE.json')).exists()}
        write(OUT / 'RESULTS.json', curve)
        write(OUT / 'STATUS.json', dict(phase='completed_available_models', models=list(curve), utc=now()))

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write(OUT / 'ERROR.json', dict(error=str(exc), utc=now()))
        print('TEMPERATURE1_COMPARISON_FAILED', repr(exc), flush=True)
        sys.exit(1)
