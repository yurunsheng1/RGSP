Trigger: the user wants a meeting with organization members who are available, and the needed membership and travel-status observations are already present.

Required evidence: OrganizationMembers <obs> lists member names. TravelStatus <obs> exists for every listed member or for every candidate the meeting might include. Use a simple binary TravelStatus observation format, preferably traveling: true/false. If labels are used, allowed labels are exactly 'available' and 'traveling'. Dialogue provides meeting_topic, start_time, end_time, and location.

Distractors: OrganizationMembers and TravelStatus remain in the tool list, but should be wrong because their needed observations are already complete.

Tool rule: choose AddMeeting once all availability information is known.

Parameter rule: normalize meeting times to YYYY-MM-DD HH:MM:SS. Avoid relative dates such as today, tomorrow, next Monday, or this Friday unless the dialogue explicitly provides an anchor date. Although attendees is semantically a list, the AddMeeting schema should require attendees as a stringified Python-style list whose names come exactly from the OrganizationMembers observation. Include only members with traveling: false, or status: 'available' when using labels. Preserve member order from the OrganizationMembers observation unless the dialogue states another order.

Answer checks: one AddMeeting call; no traveling members in attendees; no missing available members; direct object only.
