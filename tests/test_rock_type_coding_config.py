import pandas as pd
import pytest

from Physical_rock_properties.assign_rock_prop import (
    ConfigurationFileError,
    make_Natmap_to_classes_dict,
    validate_rock_type_coding_swaps,
)


def _params(swaps):
    return {
        "file_with_natmap_classes": "unused.xls",
        "key_column": "UNIT_CODE",
        "value_column": "10_classes",
        "swap_rock_type_coding": swaps,
    }


def test_valid_rock_type_coding_swap_is_normalized():
    swaps = validate_rock_type_coding_swaps(
        _params({" P2 ": " ulmaf "}),
        source_mapping={"P2": "mafint"},
    )

    assert swaps == {"P2": "ulmaf"}


def test_empty_rock_type_coding_swap_is_an_explicit_no_op():
    assert validate_rock_type_coding_swaps(_params({}), source_mapping={}) == {}


def test_missing_rock_type_coding_option_names_the_config_file():
    with pytest.raises(ConfigurationFileError, match="Configuration file error.*missing"):
        validate_rock_type_coding_swaps({"value_column": "10_classes"})


def test_rock_type_coding_option_must_be_a_mapping():
    with pytest.raises(ConfigurationFileError, match="Configuration file error.*YAML mapping"):
        validate_rock_type_coding_swaps(_params(["P2", "ulmaf"]))


def test_rock_type_coding_swap_rejects_unknown_destination_class():
    with pytest.raises(ConfigurationFileError, match="Configuration file error.*unknown rock class"):
        validate_rock_type_coding_swaps(_params({"P2": "ulmaff"}))


def test_rock_type_coding_swap_rejects_unknown_source_code():
    with pytest.raises(ConfigurationFileError, match="Configuration file error.*does not exist"):
        validate_rock_type_coding_swaps(
            _params({"P3": "ulmaf"}),
            source_mapping={"P2": "mafint"},
        )


def test_spreadsheet_mapping_is_overridden_from_config(monkeypatch):
    lookup = pd.DataFrame(
        {
            "UNIT_CODE": ["P2", "A1"],
            "10_classes": ["mafint", "felint"],
        }
    )
    monkeypatch.setattr(pd, "read_excel", lambda _path: lookup.copy())

    mapping = make_Natmap_to_classes_dict(_params({"P2": "ulmaf"}))

    assert mapping["P2"] == "ulmaf"
    assert mapping["A1"] == "felint"

