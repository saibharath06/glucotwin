"""Unit normalisation.

Internal conventions: glucose is stored in mg/dL, HbA1c as NGSP percent.
"""

from __future__ import annotations

import math

from glucotwin.config import MG_DL_PER_MMOL_L
from glucotwin.errors import DataValidationError

_GLUCOSE_ALIASES: dict[str, str] = {
    "mg/dl": "mg/dL",
    "mgdl": "mg/dL",
    "mg_dl": "mg/dL",
    "mmol/l": "mmol/L",
    "mmoll": "mmol/L",
    "mmol_l": "mmol/L",
}

_HBA1C_PERCENT_UNITS = frozenset({"%", "percent", "ngsp"})
_HBA1C_IFCC_UNITS = frozenset({"mmol/mol", "ifcc"})


def unit_key(unit: str) -> str:
    """Lower-case a unit label and strip spaces so aliases compare reliably."""
    return unit.strip().lower().replace(" ", "")


def finite_float(value: object, field: str) -> float:
    """Convert to float, rejecting booleans, non-numeric text, NaN and infinity."""
    if isinstance(value, bool):
        raise DataValidationError(f"{field} must be numeric, got a boolean")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise DataValidationError(f"{field} must be a finite number, got {value!r}")
    return number


def canonical_glucose_unit(unit: str | None) -> str:
    """Return 'mg/dL' or 'mmol/L' for a supported glucose unit label."""
    canonical = _GLUCOSE_ALIASES.get(unit_key(unit)) if unit else None
    if canonical is None:
        raise DataValidationError(
            f"unsupported glucose unit {unit!r}; expected mg/dL or mmol/L"
        )
    return canonical


def glucose_to_mg_dl(value: object, unit: str | None) -> float:
    """Convert a glucose reading to mg/dL. Plausibility is checked by the models."""
    number = finite_float(value, "glucose value")
    if canonical_glucose_unit(unit) == "mmol/L":
        number *= MG_DL_PER_MMOL_L
    return number


def hba1c_ifcc_to_ngsp(ifcc_mmol_mol: float) -> float:
    """IFCC (mmol/mol) to NGSP (%) using the IFCC-NGSP master equation."""
    return 0.09148 * ifcc_mmol_mol + 2.152


def hba1c_to_ngsp_percent(value: object, unit: str | None) -> float:
    """Return HbA1c as NGSP percent, rounded to two decimals."""
    number = finite_float(value, "HbA1c value")
    key = unit_key(unit or "")
    if key in _HBA1C_PERCENT_UNITS:
        return round(number, 2)
    if key in _HBA1C_IFCC_UNITS:
        return round(hba1c_ifcc_to_ngsp(number), 2)
    raise DataValidationError(
        f"unsupported HbA1c unit {unit!r}; expected % (NGSP) or mmol/mol (IFCC)"
    )
