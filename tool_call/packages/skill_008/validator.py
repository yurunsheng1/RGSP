from skill_library.validators import parse_tool_answer, validate_tool_skill


def validate_sample(sample):
    base = validate_tool_skill(
        sample,
        allowed_tools=("EmailReminder",),
        required_params={"EmailReminder": ("recipient", "content", "time", "location")},
        grounded_params=("recipient", "time", "location"),
    )
    errors = list(base.get("errors", []))
    checks = dict(base.get("checks", {}))
    _, params = parse_tool_answer(sample)
    recipient = str(params.get("recipient", ""))
    content = str(params.get("content", ""))
    checks["recipient_has_at"] = "@" in recipient
    checks["uses_fixed_content_template"] = "will be held at" in content and "Please be there on time." in content
    if recipient and "@" not in recipient:
        errors.append("recipient_not_email")
    if content and not checks["uses_fixed_content_template"]:
        errors.append("content_template_mismatch")
    return {"valid": not errors, "errors": errors, "checks": checks}
