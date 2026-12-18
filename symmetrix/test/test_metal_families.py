"""Metal-only integration cases use the optional seed-42 H/O JSON and NPZ files."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix.experimental import MACEFoundation, MACEPolar, NequIPFoundation


@pytest.mark.parametrize("cls", [MACEFoundation, NequIPFoundation])
@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize("skin", [-0.5, np.nan, np.inf])
def test_invalid_foundation_skin(cls, device, skin):
    with pytest.raises(ValueError, match="skin"):
        cls("unused", device=device, dtype="float32", skin=skin)


@pytest.mark.parametrize("cls", [MACEPolar, NequIPFoundation])
@pytest.mark.parametrize("dtype", ["float64", "float32-mixed"])
def test_metal_precision(cls, dtype):
    with pytest.raises(ValueError, match="float32"):
        cls("unused", device="metal", dtype=dtype)


@pytest.fixture(scope="module")
def inputs():
    folder = os.environ.get("SYMMETRIX_TEST_FAMILIES")
    if not folder:
        pytest.skip(
            "set SYMMETRIX_TEST_FAMILIES to the generated H/O fixtures on a Metal host"
        )
    return Path(folder)


def water(inputs, label):
    with np.load(inputs / (label + ".npz")) as data:
        return Atoms(
            numbers=data["numbers"],
            positions=data["positions"],
            cell=data["cell"],
            pbc=True,
        )


@pytest.mark.parametrize("label,cls", [("S", NequIPFoundation), ("polar", MACEPolar)])
def test_profiled_reverse(inputs, label, cls, monkeypatch):
    monkeypatch.setenv("SYMMETRIX_METAL_PROFILE", "1")
    path = inputs / (label + ".json")
    metal = cls(path, device="metal", dtype="float32")
    check(water(inputs, label), cls(path, device="cpu", dtype="float64"), metal)
    stats = metal.evaluator.profile
    total = stats["polar_gpu_s" if cls is MACEPolar else "nequip_gpu_s"]
    assert stats["submissions"] > 1
    assert 0 < stats["gpu_reverse_convolution_s"] <= total
    if cls is MACEPolar:
        assert 0 < stats["gpu_reverse_field_s"] <= total


def check(atoms, cpu, metal):
    atoms.calc = cpu
    e, f, s = atoms.get_potential_energies(), atoms.get_forces(), atoms.get_stress()
    atoms.calc = metal
    np.testing.assert_allclose(atoms.get_potential_energies(), e, rtol=0, atol=1e-5)
    np.testing.assert_allclose(atoms.get_forces(), f, rtol=0, atol=1e-3)
    np.testing.assert_allclose(atoms.get_stress(), s, rtol=0, atol=1e-4)
    assert abs(atoms.get_potential_energy() - e.sum()) < len(e) * 1e-5


@pytest.mark.parametrize("label", ["S", "M", "L", "XL", "S-zbl", "polar", "polar-wide"])
def test_reference_and_resize(inputs, label, monkeypatch):
    monkeypatch.delenv("SYMMETRIX_METAL_PROFILE", raising=False)
    cls = MACEPolar if label.startswith("polar") else NequIPFoundation
    path = inputs / (label + ".json")
    a = water(inputs, label)
    cpu = cls(path, device="cpu", dtype="float64")
    metal = cls(path, device="metal", dtype="float32")
    check(a, cpu, metal)
    with np.load(path.with_suffix(".npz")) as data:
        assert abs(a.get_potential_energy() - data["energy"]) < len(a) * 1e-5
        np.testing.assert_allclose(a.get_forces(), data["forces"], rtol=0, atol=1e-3)
        np.testing.assert_allclose(a.get_stress(), data["stress"], rtol=0, atol=1e-4)
    check(a.repeat((2, 1, 1)), cpu, metal)
    check(a[::-1], cpu, metal)
    assert metal.evaluator.profile["submissions"] == 3
    if cls is MACEPolar:
        a.info.update(charge=-1, spin=2)
        check(a, cpu, metal)
        for key in ("total_charge", "rounded_total_charge"):
            assert abs(metal.evaluator.profile[key] + 1) < 1e-5
        a.info.update(charge=0, spin=1)
        check(a, cpu, metal)
        for key in ("total_charge", "rounded_total_charge"):
            assert abs(metal.evaluator.profile[key]) < 1e-5
        assert metal.evaluator.profile["submissions"] == 5
        a.info["external_field"] = [0, 0, 0.1]
        with pytest.raises(ValueError, match="external field"):
            a.get_potential_energy()
        a.info["external_field"] = [0, 0, 0]
        a.pbc[2] = False
        with pytest.raises(ValueError, match="periodic"):
            a.get_forces()
    else:
        stats = metal.evaluator.profile
        assert stats["forward_groups"] >= stats["layers"] - 1
        assert 0 < stats["forward_pipelines"] <= stats["forward_groups"]
        a.positions[0, 1] += 0.01
        check(a, cpu, metal)
        a.positions[0, 1] += 0.01
        check(a, cpu, metal)
        assert metal.evaluator.profile["rebuilds"] == 4
        isolated = Atoms("O", calculator=metal)
        np.testing.assert_array_equal(isolated.get_forces(), np.zeros((1, 3)))


@pytest.mark.parametrize("label", ["polar", "polar-wide"])
def test_polar_projection_switches(inputs, label, monkeypatch):
    monkeypatch.delenv("SYMMETRIX_METAL_POLAR_PROJECTION", raising=False)
    path = inputs / (label + ".json")
    a = water(inputs, label)
    metal = MACEPolar(path, device="metal")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", "direct")
    direct = MACEPolar(path, device="metal")
    check(a, direct, metal)
    assert metal.evaluator.profile["fft_grid"] == 0
    b = a.repeat(3)
    b.rattle(stdev=0.005, seed=42)
    check(b, direct, metal)
    assert metal.evaluator.profile["fft_grid"] == 64
    assert metal.evaluator.profile["fft_order"] == 16
    assert direct.evaluator.profile["fft_grid"] == 0
    # Change fractional positions, then rotate the cell without changing its modes.
    b.positions[0, 0] += 0.01
    check(b, direct, metal)
    b.rotate(37, (1, 2, 3), rotate_cell=True)
    check(b, direct, metal)
    check(a, direct, metal)
    assert metal.evaluator.profile["fft_calls"] == 3
    assert metal.evaluator.profile["direct_calls"] == 2


@pytest.mark.parametrize(
    "projection,split", [("mesh", False), ("direct", True), ("mesh", True)]
)
def test_polar_mesh_and_split(inputs, monkeypatch, projection, split):
    a = water(inputs, "polar-wide")
    path = inputs / "polar-wide.json"
    cpu = MACEPolar(path, device="cpu")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", projection)
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_MPS", str(int(split)))
    metal = MACEPolar(path, device="metal")
    check(a, cpu, metal)
    # Rebuild the assignment stencil while reusing the reciprocal basis.
    a.positions[0] += a.cell[0] + [0.003, -0.012, 0.008]
    a.info.update(charge=-1, spin=2)
    check(a, cpu, metal)
    stats = metal.evaluator.profile
    assert stats["mesh"] == int(projection == "mesh")
    assert stats["cell_reuses"] == 1
    assert (stats.get("split_products", 0) > 0) == split
    assert abs(stats["total_charge"] + 1) < 1e-5
    b = a.repeat((3, 1, 1))
    b.set_cell(b.cell.array @ [[1, 0.02, 0], [0, 1, 0], [0, 0, 1]], scale_atoms=True)
    check(b, cpu, metal)
    check(a, cpu, metal)


def test_polar_memory_modes(inputs, monkeypatch):
    a = water(inputs, "polar-wide")
    path = inputs / "polar-wide.json"
    key = "SYMMETRIX_METAL_POLAR_MEMORY"
    monkeypatch.setenv(key, "unknown")
    with pytest.raises(RuntimeError, match=key):
        MACEPolar(path, device="metal")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_MPS", "1")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", "auto")
    monkeypatch.setenv(key, "classic")
    original = MACEPolar(path, device="metal")
    for level, mode in enumerate(("compact", "pool", "live", "prune", "stream"), 1):
        monkeypatch.setenv(key, mode)
        metal = MACEPolar(path, device="metal")
        for frame in (a, a.repeat((2, 1, 1)), a[::-1]):
            check(frame, original, metal)
        stats = metal.evaluator.profile
        assert stats["memory_level"] == level
        assert (stats["workspace_bytes"] > 0) == (level >= 2)

    # More than one angular block, with a nonempty final partial block.
    monkeypatch.delenv(key)
    default = MACEPolar(path, device="metal")
    large = a.repeat(4)
    check(large, original, default)
    stats = default.evaluator.profile
    assert stats["memory_level"] == 5
    assert stats["edges"] > 32768 and stats["edges"] % 32768 != 0
    assert (
        stats["angular_scratch_bytes"]
        < original.evaluator.profile["angular_scratch_bytes"]
    )
    check(a, original, default)
    large.positions[0, 0] += 0.003
    check(large, original, default)
    assert default.evaluator.profile["workspace_bytes"] == stats["workspace_bytes"]


@pytest.mark.parametrize("projection,small_grid", [("fft", 64), ("mesh", 32)])
def test_polar_fft_resolution(inputs, monkeypatch, projection, small_grid):
    a = water(inputs, "polar")
    path = inputs / "polar.json"
    cpu = MACEPolar(path, device="cpu")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", projection)
    fft = MACEPolar(path, device="metal")
    b = a.repeat((5, 1, 1))
    b.set_cell(b.cell.array @ [[1, 0.02, 0], [0, 1, 0], [0, 0, 1]], scale_atoms=True)
    check(b, cpu, fft)
    assert fft.evaluator.profile["fft_grid"] == 128
    check(a, cpu, fft)
    assert fft.evaluator.profile["fft_grid"] == small_grid
    wide = a.repeat((9, 3, 2))
    wide.calc = fft
    with pytest.raises(RuntimeError, match="FFT grid"):
        wide.get_forces()
    a.positions[0, 0] += 0.01
    check(a, cpu, fft)  # A failed cell change must not leave a stale reciprocal basis.
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", "auto")
    auto = MACEPolar(path, device="metal")
    check(wide, cpu, auto)
    assert auto.evaluator.profile["fft_grid"] == 0
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", "invalid")
    with pytest.raises(RuntimeError, match="SYMMETRIX_METAL_POLAR_PROJECTION"):
        MACEPolar(path, device="metal")
