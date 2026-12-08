Recognition:
- A prior GetUserToken call has already returned a token in <obs>.
- The current user request is an account action such as balance lookup, account deletion, password change, or profile/account-info retrieval.

Evidence to extract:
- The token from the successful GetUserToken observation.
- The final account intent from the latest user turn.
- For password changes, the exact old_password and new_password values.

Decision rule:
- Balance lookup -> QueryBalance.
- Closing/removing the account -> DeleteAccount.
- Changing a known password -> ModifyPassword.
- Profile or account details -> AccountInfo.
- Do not call GetUserToken again after a token has been observed.

Parameter rule:
- Copy token exactly from <obs>.
- Copy password fields exactly when ModifyPassword is selected.
- Do not pass username/password to token-only account tools unless the tool schema explicitly requires them.

Final check:
- The selected account tool matches the final intent.
- All required parameters are present and grounded in the dialogue or observations.
- The token value matches the observed token exactly.
