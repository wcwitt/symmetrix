"""Optional NequIP accuracy mode. Requires the same fixtures as test_metal_families."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix.experimental import NequIPFoundation


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_nequip_precise(monkeypatch, device):
    root = os.environ.get("SYMMETRIX_TEST_FAMILIES")
    if not root:
        pytest.skip("set SYMMETRIX_TEST_FAMILIES to the generated H/O fixtures")
    path = Path(root) / "S-zbl.json"
    with np.load(path.with_suffix(".npz")) as data:
        atoms = Atoms(
            numbers=data["numbers"],
            positions=data["positions"],
            cell=data["cell"],
            pbc=True,
        )
    monkeypatch.delenv("SYMMETRIX_NEQUIP_PRECISE", raising=False)
    baseline = NequIPFoundation(path, device=device, dtype="float32")
    monkeypatch.setenv("SYMMETRIX_NEQUIP_PRECISE", "1")
    precise = NequIPFoundation(path, device=device, dtype="float32")
    reference = NequIPFoundation(path, device="cpu", dtype="float64")
    monkeypatch.setenv("SYMMETRIX_NEQUIP_PRECISE", "0")
    assert (
        baseline.evaluator.profile["precise"]
        == reference.evaluator.profile["precise"]
        == 0
    )
    assert precise.evaluator.profile["precise"] == 1
    for frame in (atoms, atoms.repeat((2, 1, 1)), atoms[::-1]):
        frame.calc = reference
        energies, forces, stress = (
            frame.get_potential_energies(),
            frame.get_forces(),
            frame.get_stress(),
        )
        for calc in (precise, baseline):
            frame.calc = calc
            np.testing.assert_allclose(
                frame.get_potential_energies(), energies, atol=1e-5, rtol=0
            )
            np.testing.assert_allclose(frame.get_forces(), forces, atol=1e-3, rtol=0)
            np.testing.assert_allclose(frame.get_stress(), stress, atol=1e-4, rtol=0)
