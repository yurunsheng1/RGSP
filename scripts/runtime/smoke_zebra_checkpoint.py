"""Real vLLM checkpoint/resume test, separate from any benchmark evaluation."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    import vllm
    from evaluation.zebra_checkpoint import ZebraCheckpoint
    samples = [{"puzzle_id": "smoke-a"}, {"puzzle_id": "smoke-b"}]
    prompts = ["Say hello in one sentence.", "What is 2 plus 2?"]
    settings = {"model": args.model, "num_samples": 8, "seed": 0, "max_tokens": 16}
    model = vllm.LLM(model=args.model, seed=0, max_model_len=256,
                     gpu_memory_utilization=.3, enforce_eager=True)
    sampling = vllm.SamplingParams(n=8, temperature=1, top_p=1, top_k=40, max_tokens=16)
    with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
        checkpoint = ZebraCheckpoint(directory, samples, prompts, settings)
        with checkpoint.capture(model):
            outputs = model.generate(prompts, sampling_params=sampling)
        assert checkpoint.ordered_responses() == [[item.text for item in output.outputs] for output in outputs]
        restored = ZebraCheckpoint(directory, samples, prompts, settings)
        assert restored.pending == []
        assert restored.ordered_responses() == checkpoint.ordered_responses()
        # Selectively retain one completed group; verify remaining request mapping.
        Path(directory, 'puzzle_0001.json').unlink()
        partial = ZebraCheckpoint(directory, samples, prompts, settings)
        assert partial.pending == [1]
        with partial.capture(model):
            second = model.generate([prompts[1]], sampling_params=sampling)
        assert partial.ordered_responses()[0] == checkpoint.ordered_responses()[0]
        assert partial.ordered_responses()[1] == [item.text for item in second[0].outputs]
    print('REAL_VLLM_ZEBRA_CHECKPOINT_SMOKE_PASSED', flush=True)

if __name__ == '__main__':
    main()
