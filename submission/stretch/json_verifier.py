"""Bonus S3: Strict JSON verifier for `net_quantity` output.

Rejects:
- Malformed JSON or non-object top-level JSON
- Duplicate keys (e.g. '{"net_quantity": 99, "net_quantity": 12}')
- Missing or extra keys (additionalProperties=False)
- Boolean values (`true`/`false`), floats (`12.0`), strings (`"12"`), or `null`
- Truncated completions or wrong integer values
"""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_net_quantity_json(text: str) -> int | None:
    """Parse a strict JSON object `{"net_quantity": <int>}` and return the int, or None."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff `text` is valid strict JSON matching `answer` and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    if str(expected) != answer:
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    return 1.0 if value == expected else 0.0
