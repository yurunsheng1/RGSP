from abc import ABC, abstractmethod
import os
from typing import Dict, List, Tuple

from tool_call.api_bank import load_api_bank_records
from tool_call.bfcl import DEFAULT_BFCL_CATEGORIES, load_bfcl_records, parse_bfcl_response, score_bfcl_response
from tool_call.grading import parse_tool_calls, tool_calls_equal


class DatasetHandler(ABC):
    @abstractmethod
    def load_data(self) -> List[Dict[str, object]]:
        pass

    @abstractmethod
    def build_chats(self, records: List[Dict[str, object]]) -> List[List[Dict[str, str]]]:
        pass

    @abstractmethod
    def get_score(self, responses: List[str], records: List[Dict[str, object]]) -> Tuple[List[int], float]:
        pass


class APIBankDatasetHandler(DatasetHandler):
    def load_data(self) -> List[Dict[str, object]]:
        return load_api_bank_records()

    def build_chats(self, records: List[Dict[str, object]]) -> List[List[Dict[str, str]]]:
        return [
            [
                {"role": "system", "content": str(record["system"])},
                {"role": "user", "content": str(record["user"])},
            ]
            for record in records
        ]

    def get_score(self, responses: List[str], records: List[Dict[str, object]]) -> Tuple[List[int], float]:
        scores = []
        for response, record in zip(responses, records):
            calls = parse_tool_calls(response)
            score = 1 if any(tool_calls_equal(call, record["answer"]) for call in calls) else 0
            scores.append(score)
        average = sum(scores) / len(scores) if scores else 0.0
        return scores, average


class BFCLDatasetHandler(DatasetHandler):
    def __init__(self, category: str):
        if category not in DEFAULT_BFCL_CATEGORIES:
            raise ValueError(f"Unsupported BFCL category: {category}")
        self.category = category

    def load_data(self) -> List[Dict[str, object]]:
        return load_bfcl_records(self.category)

    def build_chats(self, records: List[Dict[str, object]]) -> List[List[Dict[str, str]]]:
        chats = []
        for record in records:
            messages = record.get("bfcl_messages")
            if isinstance(messages, list):
                chats.append(messages)
            else:
                chats.append(
                    [
                        {"role": "system", "content": str(record["system"])},
                        {"role": "user", "content": str(record["user"])},
                    ]
                )
        return chats

    def get_score(self, responses: List[str], records: List[Dict[str, object]]) -> Tuple[List[int], float]:
        scores = [score_bfcl_response(response, record) for response, record in zip(responses, records)]
        average = sum(scores) / len(scores) if scores else 0.0
        return scores, average

    def parse_response(self, response: str):
        return parse_bfcl_response(response)

    def generation_num_samples(self, requested_num_samples: int) -> int:
        return int(os.getenv("SKILL_SP_BFCL_NUM_SAMPLES", str(requested_num_samples)))

    def generation_temperature(self, requested_temperature: float) -> float:
        return float(os.getenv("SKILL_SP_BFCL_TEMPERATURE", str(requested_temperature)))


def get_dataset_handler(dataset_name: str, name: str = None) -> DatasetHandler:
    if dataset_name in {"api_bank", "apibank", "API-Bank"}:
        return APIBankDatasetHandler()
    if dataset_name.startswith("bfcl_"):
        category = dataset_name[len("bfcl_") :]
        return BFCLDatasetHandler(category)
    raise ValueError(f"Dataset {dataset_name} not found")
