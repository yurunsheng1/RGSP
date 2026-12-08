from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("SymptomSearch", "EmergencyKnowledge", "QueryHealthData", "RecordHealthData"),
        required_params={
            "SymptomSearch": ("symptom",),
            "EmergencyKnowledge": ("symptom",),
            "QueryHealthData": ("user_id", "start_time", "end_time"),
            "RecordHealthData": ("user_id", "time", "health_data"),
        },
        grounded_params=("symptom", "user_id", "health_data"),
        datetime_params=("start_time", "end_time", "time"),
    )
