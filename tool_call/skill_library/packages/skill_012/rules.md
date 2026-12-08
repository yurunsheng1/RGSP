Trigger: the tool schema includes language-specific type descriptions such as Java-style or JavaScript-style values, and at least one parameter description says the argument should be passed in string representation.

Required evidence: the system field must show the relevant language/type hint in the tool description or parameter description. The dialogue must provide the semantic values needed for the target call, including any list, map, object, boolean, number, or enum value that must be represented as a string.

Distractors: include another tool with similar intent or a version that expects native JSON types only when the schema clearly distinguishes which one is correct.

Tool rule: choose the function whose language/type hint matches the requested operation and schema.

Parameter rule: when the schema says a parameter is in string representation, pass that argument as a JSON string even if the semantic value is numeric, list-like, map-like, or boolean. Preserve the wording or normalized string exactly when the dialogue provides it. Do not convert a string-representation argument into a native JSON list or object.

Answer checks: one tool call; selected tool is defined; parameters with string-representation requirements are strings; required values are grounded; no placeholder values; no native JSON conversion for values that the schema explicitly wants as strings.
