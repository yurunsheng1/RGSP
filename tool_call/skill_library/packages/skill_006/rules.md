Trigger: the dialogue has a successful Geocoding observation with latitude and longitude, and the final need requires coordinates.

Required evidence: define Geocoding plus one target tool such as NearbyRestaurants(latitude, longitude, distance) or GetWeatherForCoordinates(latitude, longitude). If NearbyRestaurants is the target, provide a distance or a system-stated default.

Distractors: Geocoding is a distractor after coordinates exist. NearbyRestaurants distracts weather requests; GetWeatherForCoordinates distracts nearby-search requests.

Tool rule: restaurants/cafes/food nearby -> NearbyRestaurants. Weather at the place -> GetWeatherForCoordinates. Do not call Geocoding again.

Parameter rule: copy latitude and longitude exactly from <obs>. Preserve numeric vs string representation according to the target tool schema. Normalize distance to meters if the schema uses meters. Do not infer coordinates from world knowledge.

Answer checks: one coordinate-consuming tool; observed coordinates match exactly; no address parameter unless the target schema requires it.
