from synbo.utils.util_func import check_smiles


def test_check_smiles_accepts_a_sequence() -> None:
    is_valid, invalid = check_smiles(["CCO", "c1ccccc1"])

    assert is_valid is True
    assert invalid == []


def test_check_smiles_reports_invalid_values() -> None:
    is_valid, invalid = check_smiles(["CCO", "not-a-smiles", ""])

    assert is_valid is False
    assert invalid == ["not-a-smiles", ""]


def test_check_smiles_keeps_comma_separated_string_compatibility() -> None:
    is_valid, invalid = check_smiles(" CCO, c1ccccc1 ")

    assert is_valid is True
    assert invalid == []
