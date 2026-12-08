---
{
  "id": "skill_009",
  "name": "Post observation id to like count",
  "description": "A tool-call pattern where UserPosts has already returned posts and the next call must request LikeCount for one observed post_id. The pattern tests ID propagation rather than copying titles or user names.",
  "added_iteration": 0
}
---

# Post observation id to like count

A tool-call pattern where UserPosts has already returned posts and the next call must request LikeCount for one observed post_id. The pattern tests ID propagation rather than copying titles or user names.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
