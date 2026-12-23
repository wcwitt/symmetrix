import json
import os

import numpy as np
import pytest

from ase.atoms import Atoms
from ase.neighborlist import neighbor_list

from symmetrix import _mace_foundation
from symmetrix.experimental import MACEFoundation

try:
    from mace.calculators import MACECalculator
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    from symmetrix.extract_mace_data import extract_mace_data
except ImportError:
    MACECalculator = None


def structures():
    w = Atoms(
        "OH2",
        positions=[[0.7, 0.9, 1.1], [1.66, 0.9, 1.1], [0.46, 1.83, 1.1]],
        cell=[[3.1, 0, 0], [0.4, 3.0, 0], [0.3, -0.5, 3.2]],
        pbc=True,
    ).repeat((2, 2, 2))
    w.rattle(0.05, seed=1)
    slab = w.copy()
    slab.pbc = [True, True, False]
    cluster = Atoms(w.numbers, positions=w.positions)
    return {"bulk": w, "slab": slab, "cluster": cluster}


@pytest.mark.parametrize("name", ["bulk", "slab", "cluster"])
def test_neighbor_list(name):
    a = structures()[name]
    i, j, S = _mace_foundation.neighbor_list(a.positions, a.cell.array, a.pbc, 5.0)
    ia, ja, Sa = neighbor_list("ijS", a, 5.0)
    assert np.all(np.diff(i) >= 0)
    assert sorted(zip(i, j, map(tuple, S))) == sorted(zip(ia, ja, map(tuple, Sa)))


@pytest.fixture(scope="module")
def mace_model(tmp_path_factory):
    model = os.environ.get("SYMMETRIX_MACE_MODEL")
    if MACECalculator is None:
        if model:
            pytest.fail(
                "SYMMETRIX_MACE_MODEL requires mace-torch and the MACE exporter"
            )
        pytest.skip("mace-torch is not available")
    cache_dir = tmp_path_factory.mktemp("mace_cache")
    if not model:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("XDG_CACHE_HOME", str(cache_dir))
            model = str(download_mace_mp_checkpoint("small-omat-0"))
    model_json = cache_dir / "mace-1-8.json"
    model_json.write_text(json.dumps(extract_mace_data(model, [1, 8])))
    return model, str(model_json)


@pytest.mark.parametrize(
    "device, dtype",
    [
        ("cpu", "float64"),
        ("cpu", "float32"),
        ("cuda", "float64"),
        ("cuda", "float32"),
        ("cuda", "float32-mixed"),
        ("metal", "float32"),
    ],
)
@pytest.mark.parametrize("name", ["bulk", "slab", "cluster"])
def test_vs_pytorch(mace_model, foundation_calculator, dtype, name):
    model, model_json = mace_model
    a = structures()[name]
    b = a.copy()
    a.calc = foundation_calculator(MACEFoundation, model_json, dtype)
    b.calc = MACECalculator(model_paths=model, device="cpu", default_dtype="float64")
    assert a.get_potential_energy() / len(a) == pytest.approx(
        b.get_potential_energy() / len(b), abs=1e-5
    )
    assert np.abs(a.get_forces() - b.get_forces()).max() < 1e-3
    if all(a.pbc):
        assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-4


@pytest.mark.parametrize("device", ["cpu", "cuda", "metal"])
def test_list_reuse(mace_model, foundation_calculator):
    a = structures()["bulk"]
    a.calc = foundation_calculator(MACEFoundation, mace_model[1], "float32")
    rng = np.random.default_rng(0)
    for size in [0.03, 0.1, 0.3, 0.2]:
        a.positions += rng.normal(0, size / 3, a.positions.shape)
        b = a.copy()
        b.calc = foundation_calculator(MACEFoundation, mace_model[1], "float32")
        assert np.abs(a.get_forces() - b.get_forces()).max() < 1e-3
