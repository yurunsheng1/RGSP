Recognition:
- The tool list contains function-like utilities with explicit required parameters.
- The current user request is a single deterministic computation, lookup, or transformation.
- One function description directly matches the requested operation.

Evidence to extract:
- The target operation from the user request.
- The required parameter names from the selected function schema.
- The value for each required parameter from the dialogue or tool description.
- Whether any optional parameter is explicitly supplied.

Decision rule:
- Select the most specific function whose description matches the requested operation.
- Do not choose a same-domain distractor whose required parameters or operation do not match.

Parameter rule:
- Fill every required parameter.
- Preserve the schema's expected value type when possible.
- Omit optional/default parameters unless the user or schema makes the exact value necessary.

Final check:
- Return exactly one tool call.
- The answer's name is one of the available function names.
- Required parameters are complete and grounded.
- No unsupported optional parameters or placeholder values are present.
