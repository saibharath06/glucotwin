import math

import pytest

from glucotwin import units
from glucotwin.errors import DataValidationError


def test_mmol_per_litre_converts_to_mg_dl():
    assert units.glucose_to_mg_dl(5.5, "mmol/L") == pytest.approx(99.1, abs=0.01)


def test_mg_dl_passes_through_unchanged():
    assert units.glucose_to_mg_dl(120, "mg/dL") == 120.0


@pytest.mark.parametrize("label", ["MG/DL", "mg/dl", " mg / dL ", "mgdl"])
def test_glucose_unit_aliases_are_case_and_space_insensitive(label):
    assert units.canonical_glucose_unit(label) == "mg/dL"


@pytest.mark.parametrize("label", ["g/L", "mol/L", "", None, "mg"])
def test_unsupported_glucose_units_are_rejected(label):
    with pytest.raises(DataValidationError):
        units.canonical_glucose_unit(label)


@pytest.mark.parametrize("bad", ["abc", float("nan"), float("inf"), True, None])
def test_non_finite_or_non_numeric_glucose_is_rejected(bad):
    with pytest.raises(DataValidationError):
        units.glucose_to_mg_dl(bad, "mg/dL")


def test_hba1c_ifcc_converts_to_ngsp_master_equation():
    assert units.hba1c_to_ngsp_percent(48, "mmol/mol") == pytest.approx(6.54, abs=0.005)


def test_hba1c_percent_passes_through():
    assert units.hba1c_to_ngsp_percent(7.2, "%") == pytest.approx(7.2)


def test_hba1c_unknown_unit_rejected():
    with pytest.raises(DataValidationError):
        units.hba1c_to_ngsp_percent(7.2, "mg/dL")


def test_converted_values_are_finite():
    assert math.isfinite(units.glucose_to_mg_dl(7.0, "mmol/l"))
