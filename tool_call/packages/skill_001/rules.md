Trigger: the user wants a token-required operation, has supplied username and password, and there is no prior <obs> containing a token.

Required evidence: include GetUserToken in the tool list. Include one authenticated distractor such as QueryBalance, DeleteAccount, ModifyPassword, AddAgenda, or ModifyMeeting. The dialogue must contain exact username and password.

Tool rule: choose GetUserToken. Do not choose the final business action before a token exists.

Parameter rule: copy username and password exactly from the latest user-provided credentials. If multiple credential sets appear, the latest active set must be unambiguous; otherwise the dialogue state should contain only one credential set. If an earlier credential set is corrected later, use only the corrected/latest credentials. Do not include the user's final goal fields in GetUserToken.

Answer checks: answer is {"name": "GetUserToken", "parameters": {"username": ..., "password": ...}}. There is exactly one call and no natural-language response.
