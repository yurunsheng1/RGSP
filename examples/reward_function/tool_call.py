from typing import Dict, List

from tool_call.grading import score_tool_call_response


def compute_score(
    predicts: List[str],
    ground_truths: List[object],
    format_weight: float = 0.1,
    require_think: bool = False,
    require_single_call: bool = False,
) -> List[Dict[str, float]]:
    scores = []
    for predict, ground_truth in zip(predicts, ground_truths):
        parts = score_tool_call_response(
            predict,
            ground_truth,
            require_think=require_think,
            require_single_call=require_single_call,
        )
        accuracy_score = parts["accuracy"]
        format_score = parts["format"]
        scores.append(
            {
                "overall": (1.0 - format_weight) * accuracy_score + format_weight * format_score,
                "format": format_score,
                "accuracy": accuracy_score,
            }
        )
    return scores


def compute_accuracy_score(
    predicts: List[str], ground_truths: List[object],
    require_think: bool = False, require_single_call: bool = False,
) -> List[Dict[str, float]]:
    """Binary correctness reward; format remains diagnostic only."""
    return compute_score(predicts, ground_truths, format_weight=0.0,
                         require_think=require_think, require_single_call=require_single_call)
