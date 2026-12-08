"""Load all independent GPU engines, generate once, and verify clean shutdown."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-environment', type=Path, required=True)
    args = parser.parse_args()
    env = json.loads(args.run_environment.read_text())
    os.environ.update(env)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'
    from logical_reasoning.engine_pool import EnginePool
    from evaluation.zebra_checkpoint import atomic_json
    import vllm
    started = time.monotonic()
    with EnginePool(args.model, range(8)) as engine:
        loaded = time.monotonic()
        outputs = engine.generate(['Reply with the word OK.'] * 8,
                                  vllm.SamplingParams(temperature=0, max_tokens=8),
                                  seeds=list(range(8)))
        assert len(outputs) == 8
        assert all(result.outputs and result.outputs[0].token_ids for result in outputs)
        generated = time.monotonic()
    atomic_json(args.output, {'passed': True, 'model': args.model, 'gpus': 8,
        'rendezvous': 'per_worker_HashStore', 'load_seconds': loaded-started,
        'generate_seconds': generated-loaded, 'close_seconds': time.monotonic()-generated,
        'outputs': [result.outputs[0].text for result in outputs]})
    print('ENGINE_POOL_EIGHT_GPU_SMOKE_PASSED', flush=True)


if __name__ == '__main__':
    main()
