---
{
  "id": "skill_012",
  "name": "Language-specific string representation parameters",
  "description": "A tool-call pattern where the schema describes parameters from another programming-language type system and says that some values should be passed as string representations. The pattern tests preserving the schema's representation requirements rather than converting values to native JSON types.",
  "added_iteration": 0
}
---

# Language-specific string representation parameters

A tool-call pattern where the schema describes parameters from another programming-language type system and says that some values should be passed as string representations. The pattern tests preserving the schema's representation requirements rather than converting values to native JSON types.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules used only by offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: curriculum and sampling statistics.
