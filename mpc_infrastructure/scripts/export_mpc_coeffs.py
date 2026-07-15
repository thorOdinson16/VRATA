"""
Export polynomial approximation coefficients for MP-SPDZ.

The numerical approximation modules fit the polynomial coefficients in
Python. This script exports those coefficients into a JSON file so both
the Python implementation and the MP-SPDZ implementation use the exact
same values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from numerical_methods.approximations.exp_approx import (
    EXP_APPROX_DEGREE,
    EXP_APPROX_DOMAIN,
    fit_exp_approx,
)
from numerical_methods.approximations.ln_approx import (
    LN_APPROX_DEGREE,
    LN_APPROX_DOMAIN,
    fit_ln_approx,
)


OUTPUT_PATH: Final = (
    Path(__file__).resolve().parent.parent
    / "config"
    / "mpc_coeffs.json"
)


def export_coefficients() -> Path:
    """Generate and export approximation coefficients."""

    ln_coeffs = fit_ln_approx()
    exp_coeffs = fit_exp_approx()

    payload = {
        "ln": {
            "degree": LN_APPROX_DEGREE,
            "domain": list(LN_APPROX_DOMAIN),
            "coefficients": ln_coeffs.tolist(),
        },
        "exp": {
            "degree": EXP_APPROX_DEGREE,
            "domain": list(EXP_APPROX_DOMAIN),
            "coefficients": exp_coeffs.tolist(),
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    return OUTPUT_PATH


if __name__ == "__main__":
    path = export_coefficients()
    print(f"Exported coefficients to {path}")