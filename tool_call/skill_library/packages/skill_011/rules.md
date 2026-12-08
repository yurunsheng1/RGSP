Trigger: the user asks for a deterministic computation, lookup, or transformation that is exactly covered by one function-like tool schema.

Required evidence: define one target function with an explicit required-parameter list and optionally one or two same-domain distractor functions. The user dialogue must provide every required value in plain text. The tool schema should use compact parameter descriptions, including type information when helpful.

Distractors: include tools with similar names or adjacent purposes only when the final user intent clearly selects one target function. Avoid broad multi-step workflows; this pattern is about a single immediate function call.

Tool rule: choose the function whose description and required parameters match the current user request. Do not choose a more general helper when a specific function directly satisfies the request.

Parameter rule: fill all required parameters from grounded user values. Preserve numeric vs string representation according to the schema. Include optional parameters only when the user explicitly provides a value or the schema states that the default value should be passed.

Answer checks: exactly one tool call; the selected function is defined in the system field; all required parameters are present; parameter values are grounded in the dialogue or schema; no placeholder values, ellipses, or unsupported optional fields.
