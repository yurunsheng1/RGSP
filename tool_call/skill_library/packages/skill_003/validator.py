from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("AppointmentRegistration", "QueryRegistration", "ModifyRegistration", "CancelRegistration"),
        required_params={
            "AppointmentRegistration": ("patient_name", "date", "doctor_name"),
            "QueryRegistration": ("patient_name", "date"),
            "ModifyRegistration": ("appointment_id", "new_appointment_date", "new_appointment_doctor"),
            "CancelRegistration": ("appointment_id",),
        },
        grounded_params=("patient_name", "doctor_name", "appointment_id", "new_appointment_doctor"),
        date_params=("date", "new_appointment_date"),
    )
