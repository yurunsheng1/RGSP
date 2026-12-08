Recognition:
- Meeting details have already been returned by QueryMeeting.
- The remaining task is to send an email reminder for one unambiguous meeting.

Evidence to extract:
- Recipient email from the user turn or prior observation.
- Selected meeting_name, meeting_time, and meeting_location from the QueryMeeting observation.
- Any selector that disambiguates among multiple observed meetings.

Decision rule:
- Choose EmailReminder when the meeting details are already available.
- Do not call QueryMeeting again unless the selected meeting cannot be identified from existing observations.

Parameter rule:
- recipient is the exact email address provided in the dialogue or observation.
- time and location are copied from the selected meeting observation.
- content must use this deterministic template: "<meeting_name> will be held at <meeting_location> on <meeting_time>. Please be there on time."
- Do not infer email addresses from names.

Final check:
- One EmailReminder call is produced.
- recipient, content, time, and location are exact and grounded.
- The selected meeting is unambiguous.
