from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("AddMeeting",),
        required_params={"AddMeeting": ("meeting_topic", "start_time", "end_time", "location", "attendees")},
        grounded_params=("meeting_topic", "start_time", "end_time", "location"),
        datetime_params=("start_time", "end_time"),
    )
