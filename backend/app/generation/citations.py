"""Parse and validate the [S#] labels a model puts in its answer.

The "S" prefix keeps them apart from the numeric references ([12]) that paper text
is full of. Validation proves the cited excerpt exists, not that it supports the claim.
"""

from __future__ import annotations

import re

_GROUP = re.compile(r"(\s*)\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")


def extract_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Drop labels pointing to unknown sources; return the text and cited numbers in order."""
    cited: list[int] = []

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(2))]
        valid = [n for n in numbers if 1 <= n <= source_count]
        cited.extend(n for n in valid if n not in cited)
        if not valid:
            return ""
        if len(valid) == len(numbers):
            return match.group(0)
        return f"{match.group(1)}[{', '.join(f'S{n}' for n in valid)}]"

    return _GROUP.sub(keep_valid, text), cited
