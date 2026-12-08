---
{
  "id": "skill_011",
  "name": "Function schema required argument grounding",
  "description": "A tool-call pattern where the available tools are function-like utilities with explicit required parameters. The pattern tests mapping natural-language quantities and entities into the required argument names without adding unsupported optional fields.",
  "added_iteration": 0
}
---

# Function schema required argument grounding

A tool-call pattern where the available tools are function-like utilities with explicit required parameters. The pattern tests mapping natural-language quantities and entities into the required argument names without adding unsupported optional fields.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules used only by offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: curriculum and sampling statistics.
