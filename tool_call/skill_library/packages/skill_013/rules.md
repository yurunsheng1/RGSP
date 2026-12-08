Trigger: the correct tool schema contains a nested parameter such as preferences, filters, address, payload, options, configuration, or items, and the user provides several values that must be placed inside that nested structure.

Required evidence: the system field must show the nested schema using properties, items, enum choices, or a clear description of a dict/list/object parameter. The dialogue must state each nested value explicitly, including any normalization or enum mapping needed for the final call.

Distractors: include a flattened variant or a same-domain tool only when the nested schema clearly belongs to the correct target function.

Tool rule: choose the tool whose nested parameter captures the user's requested configuration or object update.

Parameter rule: build the nested dict/list exactly under the schema's nested parameter name. Do not flatten nested fields into top-level parameters unless the schema explicitly requires top-level fields. Preserve enum labels and normalized values from the schema.

Answer checks: one tool call; selected tool is defined; at least one answer parameter is a nested dict or list; nested values are grounded in the dialogue or enum/default schema; no ungrounded nested keys or placeholder values.
