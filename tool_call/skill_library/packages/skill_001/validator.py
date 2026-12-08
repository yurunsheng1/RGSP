from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("GetUserToken",),
        required_params={"GetUserToken": ("username", "password")},
        grounded_params=("username", "password"),
        no_extra_params=True,
    )
