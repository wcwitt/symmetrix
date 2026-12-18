"""Native Apple LAMMPS checks with local ASE regression fixtures.

Set SYMMETRIX_TEST_LAMMPS to cpu or metal and set SYMMETRIX_TEST_MP_MEDIUM
and SYMMETRIX_TEST_FAMILIES as for the ASE tests. Use one process.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from lammps import lammps

DEVICE = os.environ.get("SYMMETRIX_TEST_LAMMPS")
pytestmark = pytest.mark.skipif(not DEVICE, reason="set SYMMETRIX_TEST_LAMMPS")
MACE = "symmetrix/mace/foundation"
NEQUIP = "symmetrix/nequip/foundation"
POLAR = "symmetrix/mace/polar"


@pytest.fixture
def native():
    assert DEVICE in ("cpu", "metal")
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as engine:
        yield engine


def setup(engine, atoms, species, style, path):
    from ase.io import write
    from tempfile import TemporaryDirectory

    assert engine.has_style("pair", style.split()[0]), style
    with TemporaryDirectory() as directory:
        data = Path(directory) / "atoms.data"
        write(data, atoms, format="lammps-data", specorder=species.split(), masses=True)
        engine.commands_string(
            f"""units metal
atom_style atomic
atom_modify map yes sort 1 1.0
newton on
read_data "{data}"
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
pair_style {style}
pair_coeff * * "{path}" {species}
compute site all pe/atom
compute sumsite all reduce sum c_site
compute p all pressure NULL pair
thermo_style custom step pe nbuild c_sumsite c_p[1] c_p[2] c_p[3] c_p[4] c_p[5] c_p[6]
thermo_modify norm no
thermo 1"""
        )
    assert engine.extract_pair("symmetrix_metal") == int(DEVICE == "metal")


def compare(engine, atoms, calculators, first_id=1):
    ids = engine.numpy.extract_atom("id")[: engine.get_natoms()]
    order = np.argsort(ids)
    np.testing.assert_array_equal(ids[order], np.arange(len(atoms)) + first_id)
    energies = engine.numpy.extract_compute("site", 1, 1)[order]
    forces = engine.numpy.extract_atom("f")[order]
    # Configurational pressure in bar, LAMMPS order, to ASE stress in eV/A^3.
    pressure = engine.numpy.extract_compute("p", 0, 1)
    stress = -pressure[[0, 1, 2, 5, 4, 3]] / 1.6021765e6
    for calculator in calculators:
        atoms.calc = calculator
        diff = engine.get_thermo("pe") - atoms.get_potential_energy()
        assert abs(diff) / len(atoms) < 1e-5
        np.testing.assert_allclose(
            energies, atoms.get_potential_energies(), atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(forces, atoms.get_forces(), atol=1e-3, rtol=0)
        np.testing.assert_allclose(stress, atoms.get_stress(), atol=1e-4, rtol=0)


CASES = [(MACE, 32), (NEQUIP, 32)]
if DEVICE == "cpu":
    CASES.extend([(MACE, 64), (NEQUIP, 64), (POLAR, 64)])
else:
    CASES.append((POLAR, 32))


@pytest.mark.parametrize("base,bits", CASES)
def test_native(native, base, bits, monkeypatch):
    from ase import Atoms
    from symmetrix.experimental import MACEFoundation, NequIPFoundation, MACEPolar

    monkeypatch.setenv("SYMMETRIX_NEQUIP_PRECISE", "1")
    monkeypatch.setenv("SYMMETRIX_METAL_POLAR_PROJECTION", "direct")
    suffix = "/metal" if DEVICE == "metal" else "/float32" if bits == 32 else ""
    style = base + suffix
    if base == MACE:
        cls, species = MACEFoundation, "Sr Ti O"
        path = Path(os.environ["SYMMETRIX_TEST_MP_MEDIUM"])
        atoms = Atoms(
            "SrTiO3",
            scaled_positions=[
                [0, 0, 0],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0],
                [0.5, 0, 0.5],
                [0, 0.5, 0.5],
            ],
            cell=[3.905] * 3,
            pbc=True,
        ).repeat(5 if DEVICE == "metal" else 2)
        atoms.rattle(stdev=0.03, seed=42)
    else:
        species = "O H"
        cls = MACEPolar if base == POLAR else NequIPFoundation
        path = Path(os.environ["SYMMETRIX_TEST_FAMILIES"]) / (
            "polar.json" if base == POLAR else "S.json"
        )
        with np.load(path.with_suffix(".npz")) as data:
            atoms = Atoms(
                numbers=data["numbers"],
                positions=data["positions"],
                cell=data["cell"],
                pbc=True,
            )
        if base == POLAR:
            if DEVICE == "cpu":
                style += " direct"
            style += " charge -1 spin 2"
            atoms.info.update(charge=-1, spin=2)
    atoms.cell[1, 0] += 0.13
    atoms.cell[2, 1] -= 0.08
    atoms.wrap(eps=0)
    calculators = [cls(path, device="cpu", dtype="float64")]
    if bits == 32:
        calculators.append(cls(path, device=DEVICE, dtype="float32"))
    setup(native, atoms, species, style, path)
    assert native.extract_pair("symmetrix_precision_bits") == bits
    if base == NEQUIP:
        assert native.extract_pair("symmetrix_precise") == int(bits == 32)
    native.command("run 0")
    compare(native, atoms, calculators)
    if base == POLAR:
        assert abs(native.extract_pair("symmetrix_total_charge") + 1) < 1e-5
    # Keep sparse IDs. Re-evaluate the smaller graph before reloading the weights.
    native.commands_string(
        "group remove id 1\ndelete_atoms group remove compress no\nrun 0"
    )
    compare(native, atoms[1:], calculators, first_id=2)
    assert native.extract_pair("symmetrix_calls") == 2
    native.command(f'pair_coeff * * "{path}" {species}')
    native.command("run 0")
    compare(native, atoms[1:], calculators, first_id=2)
    assert native.extract_pair("symmetrix_calls") == 1
    # A reused list can still contain neighbours whose positions are now invalid.
    native.numpy.extract_atom("x")[0, 0] = np.nan
    with pytest.raises(Exception, match="non-finite atom coordinates"):
        native.command("run 1 pre no")


def test_cutoff_and_rebuild(native):
    from ase import Atoms
    from symmetrix.experimental import MACEFoundation

    path = Path(os.environ["SYMMETRIX_TEST_MP_MEDIUM"])
    atoms = Atoms("TiO", positions=[[0.1, 1, 1], [9.02, 1, 1]], cell=[15] * 3, pbc=True)
    ref = MACEFoundation(path, device="cpu", dtype="float64", skin=0)
    setup(native, atoms, "Ti O", MACE + ("/metal" if DEVICE == "metal" else ""), path)
    # The periodic image enters the cutoff before the half-skin rebuild.
    native.commands_string(
        "group mover id 2\ntimestep 0.001\nfix translate mover move linear 90 0 0 units box"
    )
    for step, edges, builds in [(0, 0, 0), (1, 2, 0), (2, 2, 0), (3, 2, 1)]:
        native.command("run 1 pre no" if step else "run 0")
        atoms.positions[1, 0] = 9.02 + 0.09 * step
        assert native.extract_pair("symmetrix_edges") == edges
        assert native.get_thermo("nbuild") == builds
        compare(native, atoms, [ref])
    native.commands_string("unfix translate\nset atom 2 x 0.3")
    with pytest.raises(Exception, match="closer"):
        native.command("run 0")


@pytest.mark.parametrize("base", [MACE, NEQUIP, POLAR])
def test_bad_options(native, base):
    style = base + ("/metal" if DEVICE == "metal" else "")
    assert native.has_style("pair", style)
    if DEVICE == "metal" and base != POLAR:
        with pytest.raises(Exception, match="one MPI process"):
            native.command(f"pair_style {style} mpi_message_passing")
    else:
        with pytest.raises(Exception, match="invalid|keyword|charge and spin"):
            native.command(
                f"pair_style {style} unsupported 0"
                if base == POLAR
                else f"pair_style {style} unsupported"
            )


@pytest.mark.parametrize(
    "style", [MACE, NEQUIP, POLAR] if DEVICE == "metal" else [POLAR]
)
def test_units(native, style):
    native.command("units real")
    suffix = "/metal" if DEVICE == "metal" else " direct"
    with pytest.raises(Exception, match="requires units metal"):
        native.command(f"pair_style {style}{suffix}")
