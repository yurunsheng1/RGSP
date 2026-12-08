Trigger: the system field lists two or more same-domain service functions, such as create, update, cancel, query, route, estimate, schedule, or preference-change operations.

Required evidence: the dialogue must contain an action verb or phrase that uniquely identifies one function. The selected function's required parameters must all be provided by the user, an observation, or the schema. If the domain contains IDs, names, or preferences, make the chosen entity unambiguous.

Distractors: include one or more adjacent same-domain functions whose names are plausible but wrong for the final action. Do not make the correct tool obvious only by literal name overlap; use tool descriptions and parameter requirements to disambiguate.

Tool rule: choose the function whose action semantics match the final user intent. Do not choose a lookup tool after the necessary entity or preference values are already available, and do not choose an update/cancel tool when the user only asks to query.

Parameter rule: copy entity IDs, names, locations, preferences, and enum values exactly or normalize them only when the schema specifies the normalized form. Include only parameters required or explicitly requested.

Answer checks: exactly one call; at least two candidate tools are defined; selected tool is one of them; selected tool matches the action intent; required parameters are grounded; no unrelated same-domain tool is chosen.
