---
{
  "id": "skill_015",
  "name": "Same-domain service function routing",
  "description": "A tool-call pattern where several service-style functions are available in the same domain and the next call must be selected from the user's exact action intent. The pattern tests routing among similar tools, not just copying the most salient entity.",
  "added_iteration": 0
}
---

# Same-domain service function routing

A tool-call pattern where several service-style functions are available in the same domain and the next call must be selected from the user's exact action intent. The pattern tests routing among similar tools, not just copying the most salient entity.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules used only by offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: curriculum and sampling statistics.
