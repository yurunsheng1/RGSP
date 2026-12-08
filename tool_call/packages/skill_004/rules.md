Trigger: the final user need is medical or health-data related, with exactly one medical intent. The final user turn must not combine symptom search with appointment booking, health-data recording, health-data query, or emergency advice.

Required evidence: for SymptomSearch or EmergencyKnowledge, provide a concrete symptom. For QueryHealthData, provide user_id, start_time, and end_time. For RecordHealthData, provide user_id, time, and deterministic health_data in the tool schema's format.

Tool rule: possible causes or disease lookup -> SymptomSearch. Emergency handling or urgent care knowledge -> EmergencyKnowledge. Retrieve stored measurements over a time span -> QueryHealthData. Save a new measurement -> RecordHealthData. Use clear phrasing: "what disease could this indicate" for SymptomSearch, and "what first-aid steps should I take" for EmergencyKnowledge.

Parameter rule: normalize timestamps to YYYY-MM-DD HH:MM:SS. Avoid relative dates such as today, tomorrow, next Monday, or this Friday unless the dialogue explicitly provides an anchor date. Keep user_id exactly. Keep health_data exact-matchable.

Answer checks: one direct object; selected tool matches the final intent; all time spans and measurement values are present in dialogue.
