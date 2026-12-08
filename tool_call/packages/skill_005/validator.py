from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("AddReminder", "QueryReminder", "ModifyReminder", "DeleteReminder"),
        forbidden_tools=("GetUserToken",),
        required_params={
            "AddReminder": ("token", "content", "time"),
            "QueryReminder": ("token",),
            "ModifyReminder": ("token", "reminder_id"),
            "DeleteReminder": ("token", "reminder_id"),
        },
        grounded_params=("token", "content", "reminder_id"),
        datetime_params=("time", "start_time", "end_time"),
    )
