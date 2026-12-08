Recognition:
- The schema mentions a programming-language type system or says that one or more parameters are string representations.
- The final user request asks for one function call using those schema conventions.

Evidence to extract:
- The target function name and required parameters.
- Which parameters require string representation.
- The exact semantic value for each parameter from the user request.

Decision rule:
- Select the function whose description matches the user intent and whose schema owns the required representation.
- Do not select a native-type variant when the request is for the string-representation schema.

Parameter rule:
- For string-representation parameters, output a JSON string.
- Keep list-like, object-like, numeric, or boolean values as strings when the schema requires it.
- Use native JSON types only for parameters whose schema does not require string representation.

Final check:
- Exactly one tool call is returned.
- String-representation parameters are JSON strings.
- Required values are grounded in the dialogue or schema.
