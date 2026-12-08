Recognition:
- A prior GetOccupationSalary observation already provides the salary.
- The current user request asks for tax information based on that salary.

Evidence to extract:
- salary from the salary observation.
- The TaxCalculator schema's expected salary type or format.
- Whether the final request asks for tax, not for another salary lookup.

Decision rule:
- Choose TaxCalculator when salary has already been observed.
- Do not call GetOccupationSalary again after the salary value is available.

Parameter rule:
- Copy salary exactly from <obs>.
- Preserve numeric vs string representation according to the TaxCalculator schema.
- Do not pass occupation to TaxCalculator unless its schema explicitly requires it.

Final check:
- One TaxCalculator call is produced.
- salary matches the observed salary exactly.
- No redundant occupation-salary query is made.
