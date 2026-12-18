"""Periodic PolarMACE graph and dense tiling regressions."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from symmetrix._mace_foundation import neighbor_list
from symmetrix.experimental import MACEPolar


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "unknown"])
def test_invalid_skin(value, monkeypatch):
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_SKIN", value)
    with pytest.raises(ValueError, match="SYMMETRIX_METAL_POLAR_SKIN"):
        MACEPolar("unused", device="metal")


def test_polar_skin():
    calc = MACEPolar.__new__(MACEPolar)
    calc.evaluator = SimpleNamespace(r_cut=2.0)
    calc._candidates = None
    calc._skin = 0.5
    builds = []

    def build(*args):
        builds.append(1)
        return neighbor_list(*args)

    calc._neighbor_list = build
    x = np.array([[0.0, 0.0, 0.0], [2.125, 0.0, 0.0]])
    cell = np.diag([4.0, 4.0, 4.0])

    def check(count):
        i, j, d, r = calc._edges(x, cell)
        assert len(builds) == count
        a, b, s = neighbor_list(x, cell, np.ones(3, dtype=bool), 2.0)
        expected = x[b] - x[a] + s @ cell
        assert sorted(zip(i, j, map(tuple, d))) == sorted(
            zip(a, b, map(tuple, expected))
        )
        np.testing.assert_allclose(r, np.linalg.norm(d, axis=1))
        return len(r)

    assert check(1) == 2  # Across the periodic boundary.
    x[1, 0] = 2.0
    assert check(1) == 0  # Both images exactly at the cutoff.
    x[1, 0] = 1.9375
    assert check(1) == 2
    x[1, 0] = 1.875
    check(2)  # Exactly half the skin from the saved coordinates.
    cell[0, 1] = 0.25
    check(3)
    x = np.vstack([x, [1.5, 1.0, 0.0]])
    check(4)
    x[0] += cell[0]
    check(5)


def test_polar_tiled_skin(monkeypatch):
    folder = os.environ.get("SYMMETRIX_TEST_FAMILIES")
    if not folder:
        pytest.skip(
            "set SYMMETRIX_TEST_FAMILIES to the generated H/O fixtures on a Metal host"
        )
    path = Path(folder) / "polar-wide.json"
    with np.load(path.with_suffix(".npz")) as data:
        a = Atoms(
            numbers=data["numbers"],
            positions=data["positions"],
            cell=data["cell"],
            pbc=True,
        )
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_SKIN", "0.25")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_TILED", "1")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_GROUPED", "1")
    monkeypatch.delenv("SYMMETRIX_METAL_POLAR_MPS", raising=False)
    metal = MACEPolar(path, device="metal")
    cpu = MACEPolar(path, device="cpu")
    assert metal.evaluator.profile["tiled"] == 1
    assert metal.evaluator.profile["forward_groups"] > 0
    moved = a.copy()
    moved.positions[1, 0] += 0.02
    for frame in (a, moved, moved[:-3], moved.repeat((2, 1, 1))):
        frame.calc = cpu
        e, f, s = frame.get_potential_energies(), frame.get_forces(), frame.get_stress()
        frame.calc = metal
        np.testing.assert_allclose(frame.get_potential_energies(), e, atol=1e-5, rtol=0)
        np.testing.assert_allclose(frame.get_forces(), f, atol=1e-3, rtol=0)
        np.testing.assert_allclose(frame.get_stress(), s, atol=1e-4, rtol=0)
