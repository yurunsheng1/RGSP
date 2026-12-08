Recognition:
- UserPosts has already returned multiple posts.
- The final user request asks for the like count of exactly one observed post.

Evidence to extract:
- The observed post list, including post_id and title/snippet/position.
- The user's selector for the target post: title, ordinal, or quoted snippet.
- The matching post_id from the selected observation entry.

Decision rule:
- Choose LikeCount for the selected post.
- Do not call UserPosts again after the relevant posts are already observed.

Parameter rule:
- Copy post_id exactly from the matching observation entry.
- Do not pass user_id, title, or post text to LikeCount unless the schema explicitly requires it.
- If the selector matches multiple posts, the dialogue is ambiguous; do not invent a tie-breaker.

Final check:
- Exactly one LikeCount call is produced.
- post_id matches the selected observed post.
- No ungrounded or wrong post identifier is used.
