from skill_library.validators import validate_tool_skill


def validate_sample(sample):
    return validate_tool_skill(
        sample,
        allowed_tools=("NearbyRestaurants", "GetWeatherForCoordinates"),
        forbidden_tools=("Geocoding",),
        required_params={
            "NearbyRestaurants": ("latitude", "longitude"),
            "GetWeatherForCoordinates": ("latitude", "longitude"),
        },
        grounded_params=("latitude", "longitude", "distance"),
    )
