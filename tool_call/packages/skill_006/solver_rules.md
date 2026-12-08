Recognition:
- A prior Geocoding call has already returned latitude and longitude.
- The current request needs a coordinate-consuming service such as nearby search or weather at that location.

Evidence to extract:
- latitude and longitude from the Geocoding observation.
- The final service intent: nearby restaurants/food/cafes or weather.
- Any explicit distance value, including units, if the selected tool requires distance.

Decision rule:
- Nearby restaurants, cafes, or food -> NearbyRestaurants.
- Weather at the geocoded place -> GetWeatherForCoordinates.
- Do not call Geocoding again when coordinates are already observed.

Parameter rule:
- Copy latitude and longitude exactly from <obs>, preserving string vs numeric style if the schema requires it.
- Convert distance only when the unit conversion is explicit and deterministic.
- Do not infer coordinates from place names or world knowledge.

Final check:
- The selected tool consumes coordinates rather than an address.
- Observed coordinates match the answer exactly.
- No redundant Geocoding call is made.
