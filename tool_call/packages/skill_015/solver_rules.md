Recognition:
- The system lists multiple same-domain service functions.
- The final user request expresses one specific action such as query, create, update, cancel, estimate, route, schedule, or modify.

Evidence to extract:
- The final action verb or phrase.
- The candidate function descriptions and required parameters.
- Grounded entity IDs, names, locations, preferences, or enum values.

Decision rule:
- Choose the function whose action semantics match the final user intent.
- Use descriptions and required parameters to resolve same-domain distractors.
- Do not repeat a lookup when the needed values are already present.

Parameter rule:
- Fill required parameters from explicit dialogue or observations.
- Preserve exact IDs and enum labels.
- Omit unrelated parameters from other same-domain tools.

Final check:
- Exactly one tool call is returned.
- The selected tool is defined in the system prompt.
- The selected action and parameters match the final user request.
