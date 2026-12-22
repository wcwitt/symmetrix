import json
import os

import numpy as np
import pytest
from lammps import lammps

try:
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    from symmetrix.experimental import MACEFoundation
    from symmetrix.extract_mace_data import extract_mace_data
except ImportError:
    MACEFoundation = None


@pytest.fixture(scope="module")
def mace_model(tmp_path_factory):
    model = os.environ.get("SYMMETRIX_MACE_MODEL")
    if MACEFoundation is None:
        if model:
            pytest.fail(
                "SYMMETRIX_MACE_MODEL requires mace-torch and the MACE exporter"
            )
        pytest.skip("symmetrix and mace-torch are not available")
    cache_dir = tmp_path_factory.mktemp("mace_cache")
    if not model:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("XDG_CACHE_HOME", str(cache_dir))
            model = str(download_mace_mp_checkpoint("small-omat-0"))
    model_json = cache_dir / "mace-1-8.json"
    model_json.write_text(json.dumps(extract_mace_data(model, [1, 8])))
    return str(model_json)


KOKKOS = [
    "-screen",
    "none",
    "-k",
    "on",
    "g",
    "1",
    "-sf",
    "kk",
    "-pk",
    "kokkos",
    "newton",
    "on",
    "neigh",
    "half",
]


@pytest.mark.parametrize(
    "cmdargs, pair_style",
    [
        (["-screen", "none"], "symmetrix/mace/foundation"),
        (["-screen", "none"], "symmetrix/mace/foundation no_domain_decomposition"),
        (["-screen", "none"], "symmetrix/mace/foundation mpi_message_passing"),
        (["-screen", "none"], "symmetrix/mace/foundation/float32"),
        (["-screen", "none"], "symmetrix/mace/foundation/float32 mpi_message_passing"),
        pytest.param(
            ["-screen", "none", "-log", "none"],
            "symmetrix/mace/foundation/metal",
            marks=pytest.mark.skipif(
                os.environ.get("SYMMETRIX_TEST_LAMMPS") != "metal",
                reason="set SYMMETRIX_TEST_LAMMPS=metal on an Apple GPU",
            ),
        ),
        (KOKKOS, "symmetrix/mace/foundation"),
        (KOKKOS, "symmetrix/mace/foundation mpi_message_passing"),
        (KOKKOS, "symmetrix/mace/foundation/float32"),
        (KOKKOS, "symmetrix/mace/foundation/float32 mpi_message_passing"),
        (KOKKOS, "symmetrix/mace/foundation/float32-mixed"),
    ],
)
def test_water(mace_model, cmdargs, pair_style):
    from ase.atoms import Atoms

    rng = np.random.default_rng(0)
    a = Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
        cell=[3.1] * 3,
        pbc=True,
    ).repeat((3, 3, 3))
    a.positions += rng.normal(0, 0.05, a.positions.shape)
    a.calc = MACEFoundation(mace_model, device="cpu")

    metal = pair_style.endswith("/metal")
    try:
        lmp = lammps(cmdargs=cmdargs)
    except Exception as e:
        if metal:
            raise
        pytest.skip(str(e))
    lmp.commands_string(
        """
        units           metal
        atom_style      atomic
        atom_modify     map yes sort 0 0
        boundary        p p p
        region          box block 0 9.3 0 9.3 0 9.3 units box
        create_box      2 box
        mass            1 1.008
        mass            2 15.999
        """
    )
    for p, z in zip(a.positions, a.numbers):
        lmp.command(
            f"create_atoms {1 if z == 1 else 2} single {p[0]} {p[1]} {p[2]} remap yes units box"
        )
    lmp.commands_string(
        f"""
        pair_style      {pair_style}
        pair_coeff      * * {mace_model} H O
        compute         peratom all pe/atom
        thermo_style    custom step pe pxx pyy pzz pxy pxz pyz
        run 0
        """
    )
    if metal:
        assert lmp.extract_pair("symmetrix_metal") == 1
    n = len(a)
    fp32 = metal or "float32" in pair_style
    tol = 1e-4 if "mixed" in pair_style else 1e-5 if fp32 else 1e-9
    assert lmp.get_thermo("pe") / n == pytest.approx(
        a.get_potential_energy() / n, abs=tol
    )
    pe_atom = lmp.numpy.extract_compute("peratom", 1, 1)
    assert lmp.get_thermo("pe") == pytest.approx(pe_atom[:n].sum(), abs=1e-4)
    f = lmp.numpy.extract_atom("f", nelem=n, dim=3)
    assert np.abs(f - a.get_forces()).max() < 10 * tol
    s = -a.get_stress(voigt=True) / 6.241509074460763e-07
    p = [lmp.get_thermo(k) for k in ["pxx", "pyy", "pzz", "pyz", "pxz", "pxy"]]
    assert np.abs(np.array(p) - s).max() < max(2.0, 1e-4 * np.abs(s).max())
    lmp.close()
