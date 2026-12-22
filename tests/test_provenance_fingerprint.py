import pytest

from provenance_fingerprint import fingerprint


def test_dictionary_order_does_not_change_fingerprint():
    a = {"model": "x", "sampling": {"steps": 50, "seed": 7}}
    b = {"sampling": {"seed": 7, "steps": 50}, "model": "x"}
    assert fingerprint(a) == fingerprint(b)


def test_changed_setting_changes_fingerprint():
    assert fingerprint({"steps": 50}) != fingerprint({"steps": 51})


def test_list_order_is_significant():
    assert fingerprint({"seeds": [1, 2]}) != fingerprint({"seeds": [2, 1]})


def test_fingerprint_is_hex_sha256():
    value = fingerprint({"x": 1})
    assert len(value) == 64
    assert all(c in "0123456789abcdef" for c in value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_rejected(value):
    with pytest.raises(ValueError):
        fingerprint({"value": value})


def test_invalid_metadata_rejected():
    with pytest.raises(TypeError):
        fingerprint({1: "x"})
    with pytest.raises(TypeError):
        fingerprint({"value": (1, 2)})
    with pytest.raises(TypeError):
        fingerprint(["not", "a", "dictionary"])
