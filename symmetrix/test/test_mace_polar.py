"""symmetrix.experimental.MACEPolar against PyTorch PolarMACE (mace-torch with graph_longrange) for a PolarMACE model given by
$SYMMETRIX_POLAR_MODEL, e.g. MACE-POLAR-1-M.model. Skipped without it.

The reference stress is the finite-difference derivative of the PyTorch energy: before mace-torch 0.3.17 the analytical
PolarMACE stress takes the reciprocal cell and the volume of the k-space terms from the unstrained cell, and misses
their strain derivative."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress

from symmetrix.experimental import MACEPolar

MODEL = os.environ.get("SYMMETRIX_POLAR_MODEL")


def gpu_available():
    try:
        from symmetrix._mace_polar import MACEPolarCuda  # noqa: F401
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def water(n=3, spacing=3.1, seed=0):
    """n^3 water molecules with random orientations on a cubic grid, about the density of liquid water"""
    rng = np.random.default_rng(seed)
    mol = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2400, 0.9266, 0.0]])
    numbers, positions = [], []
    for c in np.ndindex(n, n, n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        positions.extend((mol - mol.mean(0)) @ q.T + spacing * (np.array(c) + 0.5))
        numbers.extend([8, 1, 1])
    a = Atoms(
        numbers=numbers, positions=positions, cell=np.eye(3) * n * spacing, pbc=True
    )
    a.rattle(0.03, seed=seed)
    return a


def structures():
    w = water()
    triclinic = water(n=2, seed=1)
    triclinic.set_cell(
        [[6.2, 0.0, 0.0], [0.7, 6.1, 0.0], [-0.4, 0.5, 6.3]], scale_atoms=True
    )
    hydroxide = water(seed=2)
    del hydroxide[2]
    hydroxide.info.update(charge=-1, spin=1)
    radical = water(seed=3)
    del radical[5]
    radical.info.update(charge=0, spin=2)
    return {
        "water": w,
        "triclinic": triclinic,
        "hydroxide": hydroxide,
        "radical": radical,
    }


class PolarTorch(Calculator):
    """PyTorch PolarMACE in float64 with the products' U recomputed in float64 where the checkpoint stores them rounded
    to float32, as the extraction does; total charge and spin from atoms.info"""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, path):
        super().__init__()
        import mace  # noqa: F401, before e3nn: allows the full pickles e3nn and the model load
        import torch
        from mace.tools import utils

        from symmetrix.extract_mace_polar import _float64_U

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = torch.load(path, map_location=self.device, weights_only=False).to(
            self.device
        )
        model = model.to(torch.float64).eval()
        _float64_U(model)
        for q in model.parameters():
            q.requires_grad_(False)
        self.model = model
        self.z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
        self.r_max = float(model.r_max)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        from mace import data as mace_data
        from mace.tools import torch_geometric, torch_tools

        with torch_tools.default_dtype("float64"):
            keys = mace_data.KeySpecification(
                info_keys={"total_spin": "spin", "total_charge": "charge"},
                arrays_keys={},
            )
            config = mace_data.config_from_atoms(
                self.atoms, key_specification=keys, head_name=self.model.heads[0]
            )
            graph = mace_data.AtomicData.from_config(
                config, z_table=self.z_table, cutoff=self.r_max, heads=self.model.heads
            )
            batch = next(
                iter(torch_geometric.dataloader.DataLoader([graph], batch_size=1))
            ).to(self.device)
            out = self.model(batch.to_dict(), compute_force=True)
        energy = float(out["energy"][0].detach())
        self.results = dict(
            energy=energy,
            free_energy=energy,
            forces=out["forces"].detach().cpu().numpy(),
        )


@pytest.fixture(scope="module")
def reference():
    if MODEL is None:
        pytest.skip("SYMMETRIX_POLAR_MODEL is not set")
    pytest.importorskip("graph_longrange")
    calc = PolarTorch(MODEL)
    cache = {}

    def evaluate(name):
        if name not in cache:
            a = structures()[name]
            a.calc = calc
            cache[name] = (
                a.get_potential_energy(),
                a.get_forces(),
                calculate_numerical_stress(a, eps=1e-5),
            )
        return cache[name]

    return evaluate


def devices():
    return [
        pytest.param("cpu", "float64", 1e-6, 2e-4, 5e-6, id="cpu-float64"),
        pytest.param("metal", "float32", 1e-5, 1e-3, 2e-5, id="metal-float32"),
        pytest.param(
            "cuda",
            "float32",
            5e-5,
            1e-3,
            2e-5,
            id="cuda-float32",
            marks=pytest.mark.skipif(
                not gpu_available(), reason="no CUDA build or GPU"
            ),
        ),
        pytest.param(
            "cuda",
            "float32-mixed",
            5e-5,
            1e-3,
            2e-5,
            id="cuda-float32-mixed",
            marks=pytest.mark.skipif(
                not gpu_available(), reason="no CUDA build or GPU"
            ),
        ),
    ]


@pytest.mark.parametrize("name", ["water", "triclinic", "hydroxide", "radical"])
@pytest.mark.parametrize("device,dtype,e_tol,f_tol,s_tol", devices())
def test_against_pytorch(
    polar, reference, name, foundation_calculator, device, dtype, e_tol, f_tol, s_tol
):
    a = structures()[name]
    a.calc = foundation_calculator(MACEPolar, polar, dtype)
    energy, forces, stress = reference(name)
    e, f, s = a.get_potential_energy(), a.get_forces(), a.get_stress()
    print(
        f"{name} {device} {dtype}: dE/atom {abs(e - energy) / len(a):.2e} eV, max dF {np.abs(f - forces).max():.2e} eV/A,"
        f" max dS {np.abs(s - stress).max():.2e} eV/A^3"
    )
    assert abs(e - energy) / len(a) < e_tol
    assert np.abs(f - forces).max() < f_tol
    assert np.abs(s - stress).max() < s_tol


def test_stress_finite_differences(polar):
    a = structures()["triclinic"]
    a.calc = MACEPolar(polar, device="cpu")
    stress = a.get_stress()
    numerical = calculate_numerical_stress(a, eps=1e-5)
    assert np.abs(stress - numerical).max() < 1e-6


def test_forces_finite_differences(polar):
    a = structures()["hydroxide"]
    a.calc = MACEPolar(polar, device="cpu")
    forces = a.get_forces()
    numerical = calculate_numerical_forces(a, eps=1e-5)
    assert np.abs(forces - numerical).max() < 1e-5


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_charge_and_spin_from_info(polar, foundation_calculator):
    a = structures()["water"]
    a.calc = foundation_calculator(MACEPolar, polar)
    neutral = a.get_potential_energy()
    a.info["charge"] = 1
    a.info["spin"] = 2
    cation = a.get_potential_energy()
    assert cation != neutral
    b = structures()["water"]
    b.calc = foundation_calculator(MACEPolar, polar, charge=1, spin=2)
    assert abs(b.get_potential_energy() - cation) < 1e-8 * abs(cation)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_translation_and_wrapping(polar, foundation_calculator, device):
    a = structures()["triclinic"]
    a.calc = foundation_calculator(MACEPolar, polar)
    e_tol, f_tol = (1e-8, 1e-7) if device == "cpu" else (len(a) * 1e-5, 1e-3)
    e, f = a.get_potential_energy(), a.get_forces()
    b = a.copy()
    b.positions += [3.7, -11.2, 5.1]
    b.calc = foundation_calculator(MACEPolar, polar)
    assert abs(b.get_potential_energy() - e) < e_tol
    assert np.abs(b.get_forces() - f).max() < f_tol
    b.wrap()
    assert abs(b.get_potential_energy() - e) < e_tol


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_rejects_open_boundaries_and_unknown_elements(polar, foundation_calculator):
    calc = foundation_calculator(MACEPolar, polar)
    a = structures()["water"]
    a.pbc = [True, True, False]
    a.calc = calc
    with pytest.raises(ValueError, match="periodic"):
        a.get_potential_energy()
    b = structures()["water"]
    b.numbers[0] = 6
    b.calc = calc
    with pytest.raises(ValueError, match=r"\[6\]"):
        b.get_potential_energy()
    c = structures()["water"]
    c.cell[2] = c.cell[0]
    c.calc = calc
    with pytest.raises(ValueError, match="volume"):
        c.get_potential_energy()


@pytest.mark.parametrize(
    "device,dtype,match",
    [
        ("gpu", None, "device"),
        ("cpu", "float32", "float64"),
        ("cuda", "float64", "float32"),
        ("metal", "float64", "float32"),
        ("metal", "float32-mixed", "float32"),
    ],
)
def test_rejects_unknown_device_and_dtype(device, dtype, match):
    # refused before the model file is read
    with pytest.raises(ValueError, match=match):
        MACEPolar("model.json", device=device, dtype=dtype)


@pytest.mark.parametrize("reduced", [False, True])
def test_float64_U_keeps_the_model_basis(reduced):
    """The float64 U of a float32 model is recomputed in the basis the model was built in, full or reduced, whatever
    the default of U_matrix_real on this host"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    from types import SimpleNamespace

    from e3nn import o3
    from mace.modules.symmetric_contraction import SymmetricContraction
    from mace.tools.cg import CUET_AVAILABLE, U_matrix_real

    from symmetrix.extract_mace_polar import _float64_U

    if reduced and not CUET_AVAILABLE:
        pytest.skip("the reduced basis needs cuequivariance")
    irreps_in = o3.Irreps("4x0e+4x1o+4x2e+4x3o")
    irreps_out = o3.Irreps("4x0e+4x1o")
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        s = SymmetricContraction(
            irreps_in, irreps_out, 3, use_reduced_cg=reduced, num_elements=2
        ).to(torch.float64)
    finally:
        torch.set_default_dtype(default)
    stored = {
        (o, nu): c.U_tensors(nu).clone()
        for o, c in enumerate(s.contractions)
        for nu in range(1, 4)
    }
    _float64_U(SimpleNamespace(products=[SimpleNamespace(symmetric_contractions=s)]))
    coupling = o3.Irreps([(1, ir) for _, ir in irreps_in])
    for o, c in enumerate(s.contractions):
        out = o3.Irreps([(1, irreps_out[o].ir)])
        for nu in range(1, 4):
            U, V = stored[o, nu], c.U_tensors(nu)
            assert V.shape == U.shape
            assert (V - U).abs().max() <= 1e-6 * U.abs().max()
            if not reduced:
                full = U_matrix_real(
                    coupling, out, nu, dtype=torch.float64, use_cueq_cg=False
                )
                assert torch.equal(V, full[-1])
