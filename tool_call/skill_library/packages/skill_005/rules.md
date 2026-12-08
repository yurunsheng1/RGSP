Trigger: authentication is complete and the final request is one reminder lifecycle action.

Required evidence: define GetUserToken and at least two reminder tools from AddReminder, QueryReminder, ModifyReminder, and DeleteReminder. Include token in <obs>. Include content and time whenever the selected tool schema requires them. For QueryReminder, provide the exact query fields required by the tool schema, such as content/time or an explicit start_time/end_time range. For reminder schemas, content plus time must identify exactly one reminder. If a tool schema includes reminder_id, provide a unique reminder_id directly or through a prior QueryReminder observation, and use it in the answer.

Distractors: use same-family reminder tools. Do not make unrelated tools the only distractors.

Tool rule: create/set -> AddReminder; check/find -> QueryReminder; change/reschedule/edit -> ModifyReminder; remove/cancel/delete -> DeleteReminder. Do not call GetUserToken again.

Parameter rule: copy token exactly from <obs>. Normalize time to YYYY-MM-DD HH:MM:SS. Avoid relative dates such as today, tomorrow, next Monday, or this Friday unless the dialogue explicitly provides an anchor date. Copy reminder content or reminder_id exactly from the latest user intent or observation, matching the schema.

Answer checks: one direct object; selected reminder tool; token and all identifying fields match the dialogue and schema; no ambiguous reminder target.
