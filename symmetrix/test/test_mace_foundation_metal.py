"""Optional Mac integration tests using local Sr/Ti/O exports."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import _mace_foundation
from symmetrix.experimental import MACEFoundation


@pytest.mark.parametrize("dtype", ["float64", "float32-mixed"])
def test_metal_precision(dtype):
    with pytest.raises(ValueError, match="float32"):
        _mace_foundation.MACEFoundation("unused", "metal", dtype)


@pytest.fixture(scope="module")
def calculators():
    path = os.environ.get("SYMMETRIX_TEST_MP_MEDIUM")
    if not path:
        pytest.skip("set SYMMETRIX_TEST_MP_MEDIUM to an Sr/Ti/O JSON on a Metal host")
    return (
        MACEFoundation(path, device="cpu", dtype="float64", skin=0),
        MACEFoundation(path, device="metal", dtype="float32", skin=0.5),
    )


def test_metal_rebuilds(calculators):
    cpu, metal = calculators
    assert metal.evaluator.build_info["device"] == "metal"
    initial = metal.evaluator.profile.get("rebuilds", 0)
    unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
                 scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)])
    # Grow, then shrink the buffers, including previously absent species and empty edge lists.
    isolated = Atoms("O", positions=[[0, 0, 0]])
    for a in (unit, unit.repeat((2, 2, 2)), isolated, unit.copy()):
        for d in (0., .01, .26):
            a.positions[0, 0] += d
            a.calc = cpu
            e = a.get_potential_energies()
            f = a.get_forces()
            if all(a.pbc):
                s = a.get_stress()
            a.calc = metal
            np.testing.assert_allclose(a.get_potential_energies(), e, atol=1e-5, rtol=0)
            np.testing.assert_allclose(a.get_forces(), f, atol=1e-3, rtol=0)
            if all(a.pbc):
                np.testing.assert_allclose(a.get_stress(), s, atol=1e-4, rtol=0)
    assert metal.evaluator.profile["rebuilds"] == initial + 8


def test_metal_cutoff_crossing(calculators):
    cpu, metal = calculators
    pair = Atoms("TiO", positions=[[0, 0, 0], [6.08, 0, 0]])
    initial = metal.evaluator.profile.get("rebuilds", 0)
    for distance in [6.08, 6., 5.99, 5.86, 6.01]:
        pair.positions[1, 0] = distance
        pair.calc = cpu
        e, f = pair.get_potential_energy(), pair.get_forces()
        pair.calc = metal
        assert abs(pair.get_potential_energy() - e) < 2e-5
        np.testing.assert_allclose(pair.get_forces(), f, atol=1e-3, rtol=0)
    assert metal.evaluator.profile["rebuilds"] == initial + 1


def test_metal_reverse_paths(calculators, monkeypatch):
    _, grouped = calculators
    if grouped.evaluator.profile["receiver_partitions"]:
        pytest.skip("unset SYMMETRIX_METAL_PARTS to test the default grouped path")
    assert grouped.evaluator.profile["reverse_groups"] > 0
    monkeypatch.setenv("SYMMETRIX_METAL_PARTS", "2")
    split = MACEFoundation(os.environ["SYMMETRIX_TEST_MP_MEDIUM"], device="metal", dtype="float32")
    a = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
              scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)])
    a.rattle(.03, seed=42)
    a.calc = split
    forces, stress = a.get_forces(), a.get_stress()
    assert split.evaluator.profile["receiver_partitions"] == 2
    a.calc = grouped
    np.testing.assert_allclose(a.get_forces(), forces, rtol=0, atol=1e-5)
    np.testing.assert_allclose(a.get_stress(), stress, rtol=0, atol=1e-6)


def test_metal_rejects_invalid_graph(calculators):
    _, metal = calculators
    with pytest.raises(RuntimeError, match="closer"):
        Atoms("O2", positions=[(0, 0, 0), (.49, 0, 0)], calculator=metal).get_forces()
    with pytest.raises(RuntimeError, match="not an element"):
        Atoms("H", calculator=metal).get_forces()


def test_metal_convolution_gather(calculators, monkeypatch):
    path = os.environ["SYMMETRIX_TEST_MP_MEDIUM"]
    monkeypatch.delenv("SYMMETRIX_METAL_PARTS", raising=False)
    monkeypatch.setenv("SYMMETRIX_METAL_CONVOLUTION", "classic")
    monkeypatch.setenv("SYMMETRIX_METAL_GATHER", "0")
    legacy = MACEFoundation(path, device="metal", dtype="float32", skin=0.5)
    monkeypatch.setenv("SYMMETRIX_METAL_CONVOLUTION", "factored")
    monkeypatch.setenv("SYMMETRIX_METAL_GATHER", "1")
    candidate = MACEFoundation(path, device="metal", dtype="float32", skin=0.5)
    assert legacy.evaluator.profile["reverse_groups"] == 3
    assert candidate.evaluator.profile["reverse_groups"] == 2
    unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True, scaled_positions=[
        (0, 0, 0), (.5, .5, .5), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)])
    a = unit.repeat((5, 5, 5))
    a.cell[0, 2] += 0.1
    a.rattle(0.03, seed=43)
    for frame in (a, a[::-1], unit, a):
        frame.calc = legacy
        energy, forces, stress = frame.get_potential_energies(), frame.get_forces(), frame.get_stress()
        frame.calc = candidate
        np.testing.assert_array_equal(frame.get_potential_energies(), energy)
        np.testing.assert_allclose(frame.get_forces(), forces, atol=1e-5, rtol=0)
        np.testing.assert_allclose(frame.get_stress(), stress, atol=1e-6, rtol=0)
    if int(candidate.evaluator.build_info.get("omp_max_threads", 1)) > 1:
        assert candidate.evaluator.profile["gather_calls"] == 3
    assert not legacy.evaluator.profile.get("gather_calls")


@pytest.mark.parametrize("name,c,lmax,nodes,basis,density,zbl", [
    ("pretrained/mp-0-small", 128, 0, 128, 64, False, False),
    ("pretrained/mp-0-large-package", 256, 1, 256, 64, False, False),
    ("pretrained/mp-0-large-release", 128, 2, 128, 64, False, False),
    ("pretrained/mp-0b-medium", 128, 1, 128, 64, False, True),
    ("pretrained/mp-0b2-large", 128, 2, 128, 64, True, True),
    ("pretrained/mpa-0-medium", 128, 1, 128, 64, True, True),
    ("generated/off-small-shape", 96, 0, 96, 64, False, False),
    ("generated/off-large-shape", 224, 2, 224, 64, False, False),
    ("generated/mh-1-shape", 128, 1, 512, 96, True, False),
    ("generated/radial32-medium", 128, 1, 128, 32, False, False),
])
def test_metal_presets(name, c, lmax, nodes, basis, density, zbl):
    directory = os.environ.get("SYMMETRIX_TEST_PRESETS")
    if not directory:
        pytest.skip("set SYMMETRIX_TEST_PRESETS to the Sr/Ti/O preset export directory")
    path = Path(directory) / (name + ".json")
    cpu = MACEFoundation(path, device="cpu", dtype="float64")
    metal = MACEFoundation(path, device="metal", dtype="float32", skin=0.5)
    info = metal.evaluator.build_info
    assert info["device"] == "metal" and info["dtype"] == "float32"
    assert [int(info[k]) for k in ("channels", "L_max", "node_channels", "basis_width")] == [
        c, lmax, nodes, basis]
    assert [info[k] for k in ("gated", "density", "zbl")] == [
        "yes" if v else "no" for v in (nodes != c, density, zbl)]
    assert metal.evaluator.profile["tensor_product_paths"] == [4, 10, 17][lmax]
    atoms = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
                  scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)])
    atoms.rattle(stdev=0.05, seed=42)
    rotated = atoms[[2, 0, 3, 1, 4]]
    rotated.rotate(37, (1, 2, 3), rotate_cell=True)
    for a in (atoms, rotated):
        a.calc = cpu
        e, f, s = a.get_potential_energies(), a.get_forces(), a.get_stress()
        a.calc = metal
        np.testing.assert_allclose(a.get_potential_energies(), e, atol=1e-5, rtol=0)
        np.testing.assert_allclose(a.get_forces(), f, atol=1e-3, rtol=0)
        np.testing.assert_allclose(a.get_stress(), s, atol=1e-4, rtol=0)
        assert abs(a.get_potential_energy() - e.sum()) / len(a) < 1e-5
