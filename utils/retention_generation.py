"""Compatibility helpers scoped to retention generation, not public rollout.

Keep JSON-shape constraints on the installed vLLM 0.8 runtime. Semantic
admission remains the responsibility of the task-specific independent verifier.
"""
import json


def json_sampling_kwargs(schema):
    from vllm import sampling_params

    guided = getattr(sampling_params, "GuidedDecodingParams", None)
    if guided is not None:
        return {"guided_decoding": guided(json=schema)}
    structured = getattr(sampling_params, "StructuredOutputsParams", None)
    if structured is not None:
        return {"structured_outputs": structured(json=schema)}
    raise RuntimeError("Retention generation requires vLLM JSON-schema decoding support")


def stop_token_ids(tokenizer):
    # Preserve the current Qwen EOS semantics. Do not install Gemma/rollout hooks.
    token_id = tokenizer.eos_token_id
    if not isinstance(token_id, int) or token_id < 0:
        raise ValueError("Retention tokenizer must expose a valid EOS token")
    return [token_id]


def parse_json(text):
    """Accept a final JSON object, never an unfinished reasoning draft or repair."""
    text = text.strip()
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_json_key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("non_finite_json_constant:" + value)

    def decode(value):
        return json.loads(value, object_pairs_hook=unique, parse_constant=invalid_constant)

    try:
        # A valid JSON string may literally contain <think>; never rewrite it.
        value = decode(text)
    except ValueError:
        if not text.startswith(("{", "```")) and "</think>" in text:
            # Strip only the reasoning prefix. The final JSON can contain a
            # literal </think> string which must not become a delimiter.
            text = text.split("</think>", 1)[1].strip()
        if text.startswith("<think>"):
            raise ValueError("unfinished_thinking_block")
        if text.startswith("```"):
            lines = text.splitlines()
            if (len(lines) < 3 or lines[0].strip() not in ("```", "```json")
                    or lines[-1].strip() != "```"):
                raise ValueError("invalid_final_json_fence")
            text = "\n".join(lines[1:-1]).strip()
        value = decode(text)
    if not isinstance(value, dict):
        raise ValueError("retention_proposal_must_be_object")
    return value
