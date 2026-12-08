Trigger: the user's posts have already been retrieved, and the final request asks for the like count of one post.

Required evidence: define UserPosts(user_id) and LikeCount(post_id). The observation must include at least two posts with distinct post_id values. The final request must identify exactly one post by title, ordinal, or quoted snippet.

Distractors: UserPosts is a distractor because posts are already available. Search-like tools are wrong if they do not use post_id.

Tool rule: choose LikeCount for the selected post.

Parameter rule: copy post_id exactly from the matching observation entry. Do not pass user_id, post title, or post text to LikeCount unless the tool schema requires it.

Answer checks: one LikeCount call; post_id matches the selected post; no ambiguity among posts.
