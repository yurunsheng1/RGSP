Recognition:
- The target schema has required parameters and optional/default parameters.
- The user request can be satisfied by one immediate tool call.

Evidence to extract:
- Required parameter names and values.
- Optional parameters and their defaults.
- Which optional values, if any, the user explicitly overrides.

Decision rule:
- Select the tool that directly satisfies the request.
- Prefer the minimal grounded call over a call with unnecessary optional fields.

Parameter rule:
- Include required parameters.
- Include optional/default parameters only when explicitly requested, observed, or schema-mandated.
- Do not hallucinate values for optional parameters.

Final check:
- One tool call is returned.
- Required arguments are present.
- Any optional argument in the answer has clear evidence.
