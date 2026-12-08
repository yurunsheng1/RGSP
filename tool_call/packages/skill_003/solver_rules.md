Recognition:
- The current user request is a medical appointment lifecycle action: book/register, query/check, modify/reschedule/change doctor, or cancel.

Evidence to extract:
- Patient name, appointment date, doctor name, appointment_id, new date, and new doctor as required by the selected tool schema.
- Any prior observation that supplies an appointment_id.
- The latest action verb in the final user request.

Decision rule:
- Book/register -> AppointmentRegistration.
- Check/find an existing registration -> QueryRegistration.
- Reschedule/change doctor/change appointment details -> ModifyRegistration.
- Cancel/remove a registration -> CancelRegistration.

Parameter rule:
- Normalize appointment dates to YYYY-MM-DD when the date is explicitly anchored.
- Copy appointment_id as a string from the user turn or prior observation; do not invent one.
- Copy patient and doctor names exactly except for harmless punctuation.

Final check:
- Exactly one appointment tool is called.
- Required fields for that tool are present.
- ModifyRegistration and CancelRegistration never use an ungrounded appointment_id.
