import json
import re
from collections.abc import Mapping
from os import PathLike
from typing import Any, TextIO


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def sanitize_for_json(value: Any) -> Any:
    if isinstance(value, str):
        return _SURROGATE_RE.sub("\ufffd", value)
    if isinstance(value, Mapping):
        return {
            (_SURROGATE_RE.sub("\ufffd", key) if isinstance(key, str) else key): sanitize_for_json(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_for_json(item) for item in value]
    return value


def dump_json(value: Any, fp: TextIO, **kwargs: Any) -> None:
    json.dump(sanitize_for_json(value), fp, **kwargs)


def write_json(path: str | PathLike[str], value: Any, *, trailing_newline: bool = False, **kwargs: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        dump_json(value, f, **kwargs)
        if trailing_newline:
            f.write("\n")
