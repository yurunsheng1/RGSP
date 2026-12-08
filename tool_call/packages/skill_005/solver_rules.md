Recognition:
- Authentication is already complete, and a prior observation contains a token.
- The final user request is one reminder lifecycle action: add, query, modify, or delete.

Evidence to extract:
- The token from <obs>.
- Reminder content, time, reminder_id, or query range required by the selected tool schema.
- Any latest correction to reminder content or time.

Decision rule:
- Create/set a reminder -> AddReminder.
- Check/find reminder(s) -> QueryReminder.
- Change/reschedule/edit a reminder -> ModifyReminder.
- Remove/cancel/delete a reminder -> DeleteReminder.
- Do not call GetUserToken again after a token has been observed.

Parameter rule:
- Copy token exactly from <obs>.
- Normalize reminder times to YYYY-MM-DD HH:MM:SS when anchored.
- Use reminder_id when the schema requires it; otherwise use the content/time fields required by the schema.
- Use the latest user-provided reminder values after corrections.

Final check:
- The chosen reminder tool matches the final action verb.
- The target reminder is unambiguous.
- Token and identifying fields match the dialogue and observations exactly.
