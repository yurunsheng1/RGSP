Trigger: the dialogue contains a successful GetUserToken observation, and the current user request is an account action.

Required evidence: define GetUserToken plus two or more account tools from QueryBalance, DeleteAccount, ModifyPassword, and AccountInfo. Include the token in <obs>. For ModifyPassword samples, the tool schema should require token, old_password, and new_password, and the dialogue must provide both passwords.

Tool rule: QueryBalance for checking balance, DeleteAccount for closing/removing the account, ModifyPassword for changing a known password, AccountInfo for retrieving profile/account details. Do not call GetUserToken again.

Parameter rule: copy token exactly from <obs>. For ModifyPassword, copy old_password and new_password exactly. Do not pass username/password to tools whose schema only needs token.

Answer checks: one direct object, selected account tool name, all required parameters present, token matches <obs> exactly.
