"""symmetrix.experimental.MACEFoundation with MACE-Field models (https://github.com/mdi-group/mace-field).

The comparison with PyTorch needs the mace-field package, a CUDA device and a MACE-Field checkpoint given by
$SYMMETRIX_MACE_FIELD_MODEL; it is skipped without them. The checks of the plain (field-free) path run everywhere."""

import json
import os

import numpy as np
import pytest
from ase import Atoms

from symmetrix.experimental import MACEFoundation

MODEL = os.environ.get("SYMMETRIX_MACE_FIELD_MODEL")
FIELDS = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.03), (0.0, 0.0, -0.03), (0.02, -0.01, 0.03)]


def calculator(model_json, device, dtype, **kwargs):
    try:
        return MACEFoundation(model_json, device=device, dtype=dtype, **kwargs)
    except RuntimeError as e:
        no_gpu = ["built without CUDA", "no CUDA-capable device", "driver version is"]
        if device == "cuda" and any(m in str(e) for m in no_gpu):
            pytest.skip(str(e))
        raise


# ---- field-free models ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plain_json(model_cache):
    path = model_cache["mace-mp-0b3-medium-1-8.json"]
    if not path.exists():
        pytest.skip(f"{path.name} is not available")
    return str(path)


def water():
    a = Atoms(
        "OH2",
        positions=[[0.7, 0.9, 1.1], [1.66, 0.9, 1.1], [0.46, 1.83, 1.1]],
        cell=[[3.1, 0, 0], [0.4, 3.0, 0], [0.3, -0.5, 3.2]],
        pbc=True,
    ).repeat((2, 2, 2))
    a.rattle(0.05, seed=1)
    return a


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_plain_model_rejects_field(plain_json, device):
    a = water()
    a.calc = calculator(plain_json, device, "float64")
    e0 = a.get_potential_energy()
    assert "polarization" not in a.calc.results
    a.calc.electric_field = (0.0, 0.0, 0.0)
    assert a.get_potential_energy() == pytest.approx(e0, abs=1e-12)
    a.calc.electric_field = (0.0, 0.0, 0.01)
    with pytest.raises(
        RuntimeError, match="MACE-Field model|no electric-field coupling"
    ):
        a.get_potential_energy()


# ---- MACE-Field models against PyTorch --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def field_model(tmp_path_factory):
    """(torch model in float64, symmetrix JSON) for $SYMMETRIX_MACE_FIELD_MODEL"""
    if MODEL is None:
        pytest.skip("SYMMETRIX_MACE_FIELD_MODEL is not set")
    torch = pytest.importorskip("torch")
    extensions = pytest.importorskip("mace.modules.extensions")
    if not hasattr(extensions, "MACEField"):
        pytest.skip("the installed mace package has no MACEField (mace-field)")
    from symmetrix.extract_mace_field import extract_mace_field_data

    model = torch.load(MODEL, map_location="cpu", weights_only=False).to(torch.float64)
    species = [int(z) for z in model.atomic_numbers]
    path = tmp_path_factory.mktemp("mace_field") / "mace-field.json"
    path.write_text(json.dumps(extract_mace_field_data(MODEL, species)))
    return model, species, str(path)


def crystal(species, triclinic=False, seed=0):
    """A rattled 3x3x3 simple-cubic arrangement of the model's elements (only a test geometry)"""
    rng = np.random.default_rng(seed)
    n, d = 3, 2.4
    pos = d * np.array(list(np.ndindex(n, n, n)), dtype=float)
    numbers = [species[i % len(species)] for i in range(len(pos))]
    cell = n * d * np.eye(3)
    if triclinic:
        cell = cell + np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.4, 0.5, 0.0]])
        pos = pos @ np.linalg.solve(n * d * np.eye(3), cell)
    a = Atoms(numbers=numbers, positions=pos, cell=cell, pbc=True)
    a.positions += rng.normal(0, 0.08, pos.shape)
    return a


def reference(model, a, field):
    """PyTorch MACE-Field in float64: energy, forces, stress (3x3) and P = -dE/dfield for the whole cell (e*A)"""
    import torch
    from mace import data
    from mace.tools import torch_geometric, utils

    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    config = data.config_from_atoms(a)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # AtomicData takes the default dtype
    try:
        ad = data.AtomicData.from_config(
            config, z_table=z_table, cutoff=float(model.r_max)
        )
    finally:
        torch.set_default_dtype(default_dtype)
    batch = next(iter(torch_geometric.dataloader.DataLoader([ad], batch_size=1)))
    ef = torch.tensor(field, dtype=torch.float64).view(1, 3)
    out = model(
        batch.to_dict(),
        compute_force=True,
        compute_stress=True,
        compute_polarization=True,
        electric_field=ef,
        training=True,
    )
    return (
        out["energy"].item(),
        out["forces"].detach().numpy(),
        out["stress"].detach().numpy().reshape(3, 3),
        out["polarization"].detach().numpy().reshape(3) * a.get_volume(),
    )


TOL = {  # energy/atom (eV), forces (eV/A), stress (eV/A^3), P relative to max|P|
    "float64": (1e-8, 1e-4, 1e-7, 1e-8),  # forces: radial splines
    "float32": (1e-5, 1e-3, 1e-5, 1e-5),
    "float32-mixed": (1e-5, 1e-3, 1e-5, 1e-5),
}


@pytest.mark.parametrize("dtype", ["float64", "float32", "float32-mixed"])
@pytest.mark.parametrize("triclinic", [False, True])
def test_vs_pytorch(field_model, dtype, triclinic):
    from ase.stress import full_3x3_to_voigt_6_stress

    model, species, model_json = field_model
    a = crystal(species, triclinic)
    calc = calculator(model_json, "cuda", dtype)
    tE, tF, tS, tP = TOL[dtype]
    f0 = None
    for field in FIELDS:
        E, F, S, P = reference(model, a, field)
        b = a.copy()
        b.info["electric_field"] = field
        b.calc = calc
        assert b.get_potential_energy() / len(b) == pytest.approx(E / len(b), abs=tE)
        assert np.abs(b.get_forces() - F).max() < tF
        assert np.abs(b.get_stress() - full_3x3_to_voigt_6_stress(S)).max() < tS
        p = calc.results["polarization"]
        assert np.abs(p - P).max() < tP * max(np.abs(P).max(), 1.0)
        if f0 is None:
            f0 = (b.get_forces(), F)
        else:  # field-induced forces
            assert np.abs((b.get_forces() - f0[0]) - (F - f0[1])).max() < tF


def test_polarization_finite_difference(field_model):
    """P = -dE/dfield, also with the field given to the calculator instead of atoms.info"""
    _, species, model_json = field_model
    a = crystal(species, seed=1)
    field, h = np.array(FIELDS[3]), 1e-4
    calc = calculator(model_json, "cuda", "float64", electric_field=field)
    calc.calculate(a, ["energy"])
    p = calc.results["polarization"]
    fd = []
    for m in range(3):
        e = []
        for s in (1, -1):
            calc.electric_field = field + s * h * np.eye(3)[m]
            calc.calculate(a, ["energy"])
            e.append(calc.results["energy"])
        fd.append(-(e[0] - e[1]) / (2 * h))
    assert np.abs(np.array(fd) - p).max() < 1e-5 * max(np.abs(p).max(), 1.0)


def test_cpu_rejects_field_model(field_model):
    with pytest.raises(RuntimeError, match="only by the CUDA evaluator"):
        MACEFoundation(field_model[2], device="cpu", dtype="float64")
