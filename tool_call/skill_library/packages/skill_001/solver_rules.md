Recognition:
- The user wants an authenticated downstream action, and the active dialogue contains a username/password pair.
- There is no prior observation that provides a usable token for the requested account.

Evidence to extract:
- The latest active username and password, including any later correction.
- Whether a token already appears in a prior <obs>.
- The downstream tool requested by the user, only to confirm it needs authentication.

Decision rule:
- If no token observation exists, the immediate next call is GetUserToken.
- Do not call the downstream business tool before a token has been obtained.

Parameter rule:
- Copy username and password exactly from the current dialogue.
- If credentials were corrected, use only the corrected/latest pair.
- Do not include downstream-action fields in GetUserToken.

Final check:
- The answer contains exactly one <tool_call> with name GetUserToken.
- Parameters contain username and password, and no invented token or extra business-action parameters.
