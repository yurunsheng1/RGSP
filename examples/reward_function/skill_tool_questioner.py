from typing import Dict, List

from examples.reward_function.tool_questioner import (
    _contract_checks,
    _parse_outputs,
    _repetition_penalties,
    _solver_evaluate_contract_valid_samples,
    score_questioner_samples,
)


def compute_score(
    predicts: List[str],
    ground_truths: List[object],
    format_weight: float = 0.0,
    file_path: str = "",
) -> List[Dict[str, float]]:
    samples = _parse_outputs(predicts)
    contracts = _contract_checks(samples)
    solver_results = _solver_evaluate_contract_valid_samples(samples, contracts)
    penalties = _repetition_penalties(samples)
    return score_questioner_samples(
        samples,
        solver_results,
        penalties,
        contracts=contracts,
        require_consistency_for_overall=True,
        raw_outputs=predicts,
    )
