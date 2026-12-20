"""Build the placeholder rows used to sample live skills in the Questioner dataset."""

import argparse


def prepare_prompts(path):
    from datasets import Dataset, DatasetDict

    rows = {
        "system": [""] * 1024,
        "user": ["Generate a synthetic tool-call task."] * 1024,
        "answer": [""] * 1024,
    }
    DatasetDict({"train": Dataset.from_dict(rows)}).save_to_disk(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    prepare_prompts(parser.parse_args().path)
