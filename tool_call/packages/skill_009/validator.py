from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("LikeCount",),
        forbidden_tools=("UserPosts",),
        required_params={"LikeCount": ("post_id",)},
        grounded_params=("post_id",),
        no_extra_params=True,
    )
