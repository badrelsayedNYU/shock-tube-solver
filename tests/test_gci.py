import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gci import gci  # noqa: E402


def test_gci_recovers_order_and_limit():
    h = np.array([4.0, 2.0, 1.0]) * 0.01               # coarse, medium, fine
    phi = 1.0 + 3.0 * h**1.5
    cells = (1.0 / h) ** 2
    g = gci(phi, cells)
    assert np.isclose(g["p"], 1.5) and np.isclose(g["ext"], 1.0)
    assert np.isclose(g["gci"], 1.25 * abs(phi[2] - phi[1]) / phi[2] / (2**1.5 - 1))
    assert g["monotone"]


def test_gci_caps_order_at_two():
    h = np.array([4.0, 2.0, 1.0]) * 0.01
    g = gci(1.0 + h**3, (1.0 / h) ** 2)
    assert np.isclose(g["p"], 3.0) and g["p_used"] == 2.0
