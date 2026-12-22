"""symmetrix.experimental.MACEFoundation against mace-torch for a model with the shape of MACE-OMOL-0 (three layers and
a total charge and spin embedding) given by $SYMMETRIX_OMOL_MODEL, e.g. MACE-omol-0-extra-large-1024.model. Skipped
without it."""

import json
import os

import numpy as np
import pytest
from ase.build import molecule

from symmetrix.experimental import MACEFoundation

MODEL = os.environ.get("SYMMETRIX_OMOL_MODEL")
pytestmark = pytest.mark.skipif(MODEL is None, reason="SYMMETRIX_OMOL_MODEL is not set")


@pytest.fixture(scope="module")
def omol(tmp_path_factory):
    """Symmetrix JSON of the model in $SYMMETRIX_OMOL_MODEL for H, C, N and O, and the mace-torch calculator"""
    pytest.importorskip("mace")
    from mace.calculators import MACECalculator

    from symmetrix.extract_mace_data import extract_mace_data

    path = tmp_path_factory.mktemp("omol") / "omol-1-6-7-8.json"
    path.write_text(json.dumps(extract_mace_data(MODEL, [1, 6, 7, 8])))
    return str(path), MACECalculator(model_paths=MODEL, default_dtype="float64")


def structure(pbc):
    """acetamide and three water molecules, rattled; in a triclinic cell if pbc"""
    a = molecule("CH3CONH2")
    c = a.get_center_of_mass()
    for k, shift in enumerate([(3.6, 1.0, 0), (-1.5, 3.6, 1.0), (0.5, -1.5, 3.6)]):
        w = molecule("H2O")
        w.rotate(60 * k, "z")
        w.rotate(45 * k, "x")
        w.translate(c + np.array(shift))
        a += w
    a.rattle(0.05, seed=1)
    if pbc:
        a.cell = [[8.0, 0, 0], [0.6, 8.0, 0], [0.4, -0.5, 8.0]]
        a.pbc = True
        a.center()
    return a


def calculator(model_json, device, dtype):
    try:
        return MACEFoundation(model_json, device=device, dtype=dtype)
    except RuntimeError as e:
        no_gpu = ["built without CUDA", "no CUDA-capable device", "driver version is"]
        if device == "cuda" and any(m in str(e) for m in no_gpu):
            pytest.skip(str(e))
        raise


@pytest.mark.parametrize(
    "device, dtype",
    [
        ("cpu", "float64"),
        ("cpu", "float32"),
        ("cuda", "float64"),
        ("cuda", "float32"),
        ("cuda", "float32-mixed"),
    ],
)
@pytest.mark.parametrize("pbc", [False, True])
def test_vs_pytorch(omol, device, dtype, pbc):
    model_json, reference = omol
    calc = calculator(model_json, device, dtype)
    for charge, spin in [(0, 1), (1, 2), (-1, 2), (0, 3)]:
        a = structure(pbc)
        a.info["charge"], a.info["spin"] = charge, spin
        b = a.copy()
        a.calc = calc
        reference.reset()
        b.calc = reference
        assert a.get_potential_energy() / len(a) == pytest.approx(
            b.get_potential_energy() / len(b), abs=1e-5
        )
        assert np.abs(a.get_forces() - b.get_forces()).max() < 1e-3
        if pbc:
            assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-4


def test_info_overrides_defaults(omol):
    a = structure(False)
    a.calc = MACEFoundation(omol[0], device="cpu", charge=1, spin=2)
    e = a.get_potential_energy()
    a.info["charge"] = 0
    a.info["spin"] = 1
    assert a.get_potential_energy() != e
