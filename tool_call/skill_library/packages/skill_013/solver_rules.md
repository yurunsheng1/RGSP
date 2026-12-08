Recognition:
- The selected function schema includes a nested object, array, options, filters, or preferences parameter.
- The user request gives multiple preferences or fields that belong inside that nested parameter.

Evidence to extract:
- The top-level nested parameter name.
- Each nested field name allowed by the schema.
- The user-provided value or normalized enum value for each nested field.

Decision rule:
- Choose the tool whose nested parameter is designed for the requested grouped update.
- Do not choose a flattened or unrelated tool when the schema clearly groups the fields.

Parameter rule:
- Put nested values inside the correct nested dict/list.
- Preserve enum spellings and schema field names.
- Include only nested fields that are explicitly requested or required by the schema.

Final check:
- Exactly one tool call is returned.
- The answer contains a nested dict or list parameter.
- The nested values are grounded and placed under the correct top-level parameter.
