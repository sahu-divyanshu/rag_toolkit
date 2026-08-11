"""
Section 4: metadata filtering, applied as a PRE-filter - narrow the
candidate set by hard constraints (date range, tags, quarter, ACL) BEFORE
running the actual search, rather than searching everything and throwing
results away afterward (post-filter), which the notes call out as wasting
retrieval budget.
"""


def matches(chunk_metadata: dict, filters: dict) -> bool:
    for key, condition in filters.items():
        value = chunk_metadata.get(key)

        if isinstance(condition, dict) and ("from" in condition or "to" in condition):
            if value is None:
                return False
            if "from" in condition and value < condition["from"]:
                return False
            if "to" in condition and value > condition["to"]:
                return False
            continue

        if isinstance(condition, (list, set, tuple)):
            if isinstance(value, list):
                if not set(value) & set(condition):
                    return False
            elif value not in condition:
                return False
            continue

        if value != condition:
            return False

    return True


def pre_filter(chunks: list[dict], filters: dict | None) -> list[dict]:
    """Returns only the chunks whose metadata satisfies every filter.
    Run this BEFORE building/searching the indexes for a given query -
    that's what makes it a pre-filter rather than a post-filter."""
    if not filters:
        return chunks
    return [c for c in chunks if matches(c["metadata"], filters)]
