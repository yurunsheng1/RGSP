---
{
  "id": "skill_010",
  "name": "Salary observation to tax calculator",
  "description": "A tool-call pattern where GetOccupationSalary has already returned a salary and the next call must compute tax with TaxCalculator. The pattern tests using prior output fields instead of re-querying the occupation.",
  "added_iteration": 0
}
---

# Salary observation to tax calculator

A tool-call pattern where GetOccupationSalary has already returned a salary and the next call must compute tax with TaxCalculator. The pattern tests using prior output fields instead of re-querying the occupation.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
