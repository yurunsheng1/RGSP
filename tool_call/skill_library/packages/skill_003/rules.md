Trigger: the current user request is about a medical appointment lifecycle action.

Required evidence: include enough fields for the selected action. Registration needs patient_name, date, doctor_name. Query needs patient_name and date. Modification needs appointment_id, new_appointment_date, and new_appointment_doctor. Cancellation needs appointment_id. For ModifyRegistration and CancelRegistration, appointment_id must be explicitly provided by the user or appear in a prior observation.

Distractors: include same-family appointment tools. A health-data tool may appear as a mild distractor, but the appointment tools should be the main confusion.

Tool rule: register/book -> AppointmentRegistration; check/find registration -> QueryRegistration; reschedule/change doctor -> ModifyRegistration; cancel/remove -> CancelRegistration.

Parameter rule: normalize appointment dates to YYYY-MM-DD. Avoid relative dates such as today, tomorrow, next Monday, or this Friday unless the dialogue explicitly provides an anchor date. Copy appointment_id as a string. Copy doctor names and patient names exactly after resolving harmless punctuation.

Answer checks: exactly one appointment tool; no missing required fields; no invented appointment_id; direct object only.
