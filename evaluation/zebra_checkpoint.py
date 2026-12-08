"""Atomic completed-puzzle receipts for Zebra evaluation, without rebatching."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


class ZebraCheckpoint:
    def __init__(self, directory, samples, prompts, settings):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.samples = samples
        self.prompts = prompts
        self.num_samples = settings["num_samples"]
        self.record_output_details = settings.get("record_output_details", False)
        self.output_limits = settings.get("per_prompt_max_tokens")
        self.details = {}
        metadata = {"version": 1, "settings": settings, "dataset_sha256": digest(samples), "prompts_sha256": digest(prompts), "num_puzzles": len(samples)}
        path = self.directory / "metadata.json"
        if path.exists():
            if json.loads(path.read_text()) != metadata:
                raise ValueError("Zebra checkpoint model/dataset/prompt/protocol mismatch; refusing reuse")
        else:
            if list(self.directory.glob("puzzle_*.json")):
                raise ValueError("Zebra checkpoint has puzzle receipts without metadata")
            atomic_json(path, metadata)
        self.completed = {}
        for path in sorted(self.directory.glob("puzzle_*.json")):
            row = json.loads(path.read_text())
            index = row["index"]
            self._validate(index, row)
            if index in self.completed or path.name != f"puzzle_{index:04d}.json":
                raise ValueError("Duplicate or misnamed Zebra checkpoint")
            self.completed[index] = row["responses"]
            if "generation_details" in row:
                self.details[index] = row["generation_details"]
        self.pending = [i for i in range(len(samples)) if i not in self.completed]

    def _validate(self, index, row):
        if not isinstance(index, int) or not 0 <= index < len(self.samples):
            raise ValueError("Invalid Zebra checkpoint index")
        if row["puzzle_id"] != self.samples[index]["puzzle_id"] or row["prompt_sha256"] != digest(self.prompts[index]):
            raise ValueError("Zebra checkpoint puzzle identity mismatch")
        if not isinstance(row["responses"], list) or len(row["responses"]) != self.num_samples or not all(isinstance(text, str) for text in row["responses"]):
            raise ValueError("Incomplete Zebra checkpoint sample group")
        if self.record_output_details:
            details = row.get("generation_details")
            if not isinstance(details, list) or len(details) != self.num_samples:
                raise ValueError("Missing original Zebra generation details")
            for item in details:
                if (type(item.get("output_tokens")) is not int or item["output_tokens"] < 0
                        or type(item.get("prompt_tokens")) is not int or item["prompt_tokens"] < 1
                        or item.get("finish_reason") not in ("stop", "length", "abort")):
                    raise ValueError("Invalid original Zebra generation details")

    def save(self, index, texts, details=None):
        row = {"index": index, "puzzle_id": self.samples[index]["puzzle_id"], "prompt_sha256": digest(self.prompts[index]), "responses": texts}
        if details is not None:
            row["generation_details"] = details
        self._validate(index, row)
        if index in self.completed:
            if self.completed[index] != texts:
                raise ValueError("Conflicting Zebra checkpoint responses")
            if self.record_output_details and self.details[index] != details:
                raise ValueError("Conflicting Zebra checkpoint generation details")
            return
        atomic_json(self.directory / f"puzzle_{index:04d}.json", row)
        self.completed[index] = texts
        if details is not None:
            self.details[index] = details
        if len(self.completed) == 1 or len(self.completed) % 25 == 0:
            print(f"ZEBRA_CHECKPOINT persisted {len(self.completed)}/{len(self.samples)} puzzle groups", flush=True)

    @contextmanager
    def capture(self, model):
        """Observe the existing vLLM queue: same generate call and sampling params."""
        engine = model.llm_engine
        original_add = engine.add_request
        original_step = engine.step
        request_indices = {}
        position = 0

        def add(request_id, *args, **kwargs):
            nonlocal position
            if position >= len(self.pending):
                raise ValueError("Unexpected extra Zebra generation request")
            request_indices[str(request_id)] = self.pending[position]
            position += 1
            return original_add(request_id, *args, **kwargs)

        def step(*args, **kwargs):
            outputs = original_step(*args, **kwargs)
            for output in outputs:
                if output.finished:
                    index = request_indices[str(output.request_id)]
                    details = None
                    if self.record_output_details:
                        details = [{"output_tokens": len(item.token_ids),
                                    "prompt_tokens": len(output.prompt_token_ids),
                                    "max_tokens": self.output_limits[index],
                                    "finish_reason": item.finish_reason,
                                    "stop_reason": item.stop_reason}
                                   for item in output.outputs]
                    self.save(index, [item.text for item in output.outputs], details)
            return outputs

        engine.add_request = add
        engine.step = step
        try:
            yield
        finally:
            engine.add_request = original_add
            engine.step = original_step

    def ordered_responses(self):
        if len(self.completed) != len(self.samples):
            raise RuntimeError("Zebra evaluation did not finish all puzzle groups")
        return [self.completed[i] for i in range(len(self.samples))]
