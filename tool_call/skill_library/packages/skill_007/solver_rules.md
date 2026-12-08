Recognition:
- The user wants to schedule a meeting with organization members who are available.
- Prior observations already include organization membership and travel/availability status for every candidate.

Evidence to extract:
- Member list from OrganizationMembers.
- Each member's travel status or availability label from TravelStatus observations.
- Meeting topic, start_time, end_time, and location from the dialogue.

Decision rule:
- Once membership and travel status are known, choose AddMeeting.
- Do not call OrganizationMembers or TravelStatus again unless required information is actually missing.

Parameter rule:
- Include only members with traveling: false or status: available.
- Exclude members with traveling: true or status: traveling.
- Preserve member order from the OrganizationMembers observation unless the dialogue says otherwise.
- Normalize meeting times to YYYY-MM-DD HH:MM:SS when anchored.

Final check:
- The AddMeeting attendees contain no traveling members and omit no available members.
- Meeting topic, times, and location are grounded in the dialogue.
- The answer is exactly one AddMeeting tool call.
