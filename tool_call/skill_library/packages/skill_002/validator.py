from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("QueryBalance", "DeleteAccount", "ModifyPassword", "AccountInfo"),
        forbidden_tools=("GetUserToken",),
        required_params={
            "QueryBalance": ("token",),
            "DeleteAccount": ("token",),
            "ModifyPassword": ("token", "old_password", "new_password"),
            "AccountInfo": ("token",),
        },
        grounded_params=("token", "old_password", "new_password"),
    )
