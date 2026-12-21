"""Text-only controls for chronological routing experiments."""

import re
from collections.abc import Iterable


def literal_route(issue: str, known_actions: Iterable[str]) -> str | None:
    """Choose a mentioned action by suffix specificity, then position and name.

    Actions are slash-separated paths. Ignore the common repository prefix.
    Only supply actions observed before this decision. No match is an abstention.
    """
    tokens = re.findall(r"[a-z0-9]+", issue.casefold())
    matches = []
    for action in sorted(set(known_actions)):
        components = action.split("/")[1:]
        for start in range(len(components)):
            suffix = re.findall(r"[a-z0-9]+", "/".join(components[start:]).casefold())
            if not suffix:
                continue
            for index, token in enumerate(tokens):
                if token == suffix[0] and tokens[index:index + len(suffix)] == suffix:
                    matches.append((-len(suffix), index, action))
                    break
    return min(matches)[2] if matches else None
