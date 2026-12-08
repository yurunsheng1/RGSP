from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("TaxCalculator",),
        forbidden_tools=("GetOccupationSalary",),
        required_params={"TaxCalculator": ("salary",)},
        grounded_params=("salary",),
    )
