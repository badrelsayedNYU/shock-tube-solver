import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ramp_from_fluent import CP, boundary_layer, flat_plate  # noqa: E402


def test_marched_boundary_layer_reduces_to_flat_plate_at_constant_pressure():
    for c in json.loads((ROOT / "verification/fluent_ramp/ramp_cases.json").read_text()).values():
        x = np.linspace(1e-3, 1, 400) * c["L_m"]
        xb, tau, q = boundary_layer(x, np.full_like(x, c["p_inf_Pa"]), c, 0.5 * c["L_m"], steps=20)
        a, b = flat_plate(c["M"], c["T_inf_K"], c["T_wall_K"])
        root = np.sqrt(c["Re_L"] * xb / c["L_m"])
        assert np.allclose(tau, a / root * c["q_inf_Pa"], rtol=2e-3)
        assert np.allclose(q, b / root * c["rho_inf_kg_m3"] * c["U_inf_m_s"] * CP * c["T_inf_K"], rtol=2e-3)
