Trigger: the correct tool schema has both required parameters and optional parameters with default values.

Required evidence: the system field must list required parameters and describe at least one optional/default parameter. The user dialogue must provide every required value and may provide one explicit optional override.

Distractors: include a similar tool with more required fields only when the final request clearly belongs to the target tool. Avoid samples where the answer requires hidden default assumptions not written in the schema.

Tool rule: choose the tool that satisfies the user request with the smallest grounded parameter set.

Parameter rule: always include required parameters. Include an optional parameter only if the user explicitly supplies that value, a prior observation supplies it, or the schema requires passing a default value in the call. Do not invent optional values from common sense.

Answer checks: exactly one call; selected tool is defined; required parameters are complete; optional parameters in the answer are grounded or schema-mandated; no unsupported extras, placeholders, or copied default values that the schema says can be omitted.
