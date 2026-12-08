Trigger: the user wants tax information and the salary for the occupation is already available in an observation.

Required evidence: define GetOccupationSalary(occupation) and TaxCalculator(salary). Include an <obs> whose output contains salary. The final user turn must ask only for the next call.

Distractors: GetOccupationSalary is a distractor after salary exists. Calculator is a distractor if TaxCalculator is the schema-specific tax tool.

Tool rule: choose TaxCalculator, not GetOccupationSalary, when salary has already been observed.

Parameter rule: copy salary exactly from the observation. Preserve string vs numeric representation according to the TaxCalculator schema.

Answer checks: one TaxCalculator call; salary matches <obs>; no occupation parameter in the tax call unless the schema explicitly requires it.
