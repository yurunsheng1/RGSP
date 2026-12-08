Trigger: meeting details have already been retrieved, and the remaining task is to send an email reminder.

Required evidence: define QueryMeeting and EmailReminder. Use the EmailReminder schema with recipient, content, time, and location. Include recipient email in dialogue. Include an observation with meeting_name, meeting_time, and meeting_location. If multiple meetings appear, the dialogue must identify one by name, ordinal, or another exact criterion.

Distractors: QueryMeeting is a distractor after the observation. Other email/search tools may appear only if EmailReminder remains clearly correct.

Tool rule: choose EmailReminder, not QueryMeeting, when meeting details are already in <obs>.

Parameter rule: recipient is copied exactly from an email address stated by the user or prior observation; do not infer an email from a person's name and do not use placeholder recipients. time and location are copied from the selected meeting. Avoid relative meeting dates unless the observation contains an anchored timestamp. Set content deterministically as: "<meeting_name> will be held at <meeting_location> on <meeting_time>. Please be there on time." Use this exact template in the answer and make sure all template fields are present in the observation.

Answer checks: one EmailReminder call; selected meeting is unambiguous; content, time, location, and recipient are exact.
