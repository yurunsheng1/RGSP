Recognition:
- The final user need is one medical or health-data intent.
- The request should not be treated as multiple intents at once.

Evidence to extract:
- Concrete symptom text for symptom search or emergency knowledge.
- user_id, start_time, and end_time for health-data retrieval.
- user_id, time, and health_data for health-data recording.

Decision rule:
- Possible causes, diseases, or what a symptom may indicate -> SymptomSearch.
- First-aid, urgent handling, or emergency response knowledge -> EmergencyKnowledge.
- Retrieve stored measurements over a time range -> QueryHealthData.
- Save or record a new measurement -> RecordHealthData.

Parameter rule:
- Normalize timestamps to YYYY-MM-DD HH:MM:SS only when anchored in the dialogue.
- Copy user_id exactly.
- Keep health_data in the exact format required by the selected schema.
- Do not invent score-like or optional medical parameters.

Final check:
- The selected medical tool matches the final intent, not just a generic health keyword.
- Required time spans or measurement fields are grounded in the prompt.
- The answer contains one direct tool call only.
