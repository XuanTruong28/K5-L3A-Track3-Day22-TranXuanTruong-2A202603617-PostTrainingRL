"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize("text,answer,expected", [
    ('{"net_quantity": 135}', "135", 1.0),
    ('{"net_quantity": -12}', "-12", 1.0),
    ('{"net_quantity": 0}', "0", 1.0),
    ('  {"net_quantity": 42}\n', "42", 1.0),
])
def test_valid_json_cases(text, answer, expected):
    assert verify_net_quantity_json(text, answer) == expected
    assert parse_net_quantity_json(text) == int(answer)


def test_rejects_duplicate_keys():
    dup = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_net_quantity_json(dup) is None
    assert verify_net_quantity_json(dup, "12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_rejects_booleans(text, answer):
    assert parse_net_quantity_json(text) is None
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 13}', "12", False),
    ('{"net_quantity": "12"}', "12", False),
    ('{"net_quantity": 12.0}', "12", False),
    ('{"net_quantity": null}', "0", False),
    ('{"net_quantity": 12, "extra": 1}', "12", False),
    ('Kết quả: {"net_quantity": 12}', "12", False),
    ('[12]', "12", False),
    ('{"net_quantity": 12', "12", False),
    ('{"net_quantity": 12}', "12", True),
])
def test_rejects_invalid_and_wrong_values(text, answer, truncated):
    assert verify_net_quantity_json(text, answer, truncated) == 0.0
