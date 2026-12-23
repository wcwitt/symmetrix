"""Generate synthetic Metal regression fixtures. These weights have no physical meaning.

Run `python symmetrix/test/generate_metal_fixtures.py OUTPUT FAMILY` from the
repository root. Each environment needs Symmetrix, pytest and ASE. Tested
with Python 3.12 and torch 2.8.0. Use separate environments for the two e3nn
versions. No pretrained checkpoints are read or downloaded.

* mace and polar use mace-torch 0.3.16 with e3nn 0.4.4. Polar additionally
  uses graph_longrange 0.4.0 from graph_electrostatics commit 66ef875.
* nequip uses nequip 0.19.2 with e3nn 0.6.0.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.calculators.fd import calculate_numerical_stress
from test_mace_polar import PolarTorch, water


def mace(name, source):
    import torch
    from mace import modules
    from e3nn import o3
    from symmetrix.extract_mace_data import extract_mace_data

    polar = name.startswith("polar")
    torch.manual_seed(42 if polar else 11)
    torch.set_default_dtype(torch.float64)
    species = [1, 8] if polar else [8, 22, 38]
    channels = 32 if name == "polar" else 128
    if polar:
        from mace.modules.blocks import NonLinearBiasReadoutBlock
        from mace.modules.extensions import PolarMACE

        model = PolarMACE
        edge = 16 if name == "polar" else 128
        interaction = modules.RealAgnosticResidualNonLinearInteractionBlock
        options = dict(
            edge_irreps=o3.Irreps(f"{edge}x0e+{edge}x1o"),
            use_edge_irreps_first=False,
            readout_cls=NonLinearBiasReadoutBlock,
            use_agnostic_product=True,
            apply_cutoff=False,
            atomic_multipoles_max_l=1,
            field_feature_max_l=1,
            field_feature_widths=[1.0, 2.0],
            num_recursion_steps=2,
            include_electrostatic_self_interaction=True,
            add_local_electron_energy=True,
        )
    else:
        model = modules.ScaleShiftMACE
        interaction = modules.RealAgnosticResidualInteractionBlock
        options = dict(atomic_inter_scale=1.7, atomic_inter_shift=0.3)
    network = model(
        r_max=4.0 if polar else 6.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=3,
        num_interactions=2,
        interaction_cls=interaction,
        interaction_cls_first=interaction,
        num_elements=len(species),
        atomic_numbers=species,
        atomic_energies=np.array([-0.3, -1.0] if polar else [-1.1, -5.2, -3.3]),
        hidden_irreps=o3.Irreps(f"{channels}x0e+{channels}x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        avg_num_neighbors=20.0 if polar else 35.0,
        correlation=3,
        **options,
    ).eval()
    torch.save(network, source)
    data = extract_mace_data(source, species, num_spline_points=1024 if polar else 128)
    return data, PolarTorch(source) if polar else None


def nequip(name):
    from nequip.integrations.ase import NequIPCalculator
    from nequip.integrations.mixins import basic_transforms, set_global_state
    from nequip.model.nequip_models import PresetNequIPGNNModel
    from symmetrix.extract_nequip_data import extract_nequip_data

    set_global_state(allow_tf32=False)
    species = ["H", "O"]
    cutoff = 4.5 if name == "S-zbl" else 4.0
    options = {}
    if name == "S-zbl":
        options["pair_potential"] = {
            "_target_": "nequip.nn.pair_potential.ZBL",
            "chemical_species": species,
            "units": "metal",
        }
    model = PresetNequIPGNNModel(
        preset=name.split("-")[0],
        type_names=species,
        r_max=cutoff,
        seed=42,
        model_dtype="float64",
        avg_num_neighbors=20.0,
        per_type_energy_scales=1.0,
        per_type_energy_shifts=0.0,
        **options,
    ).eval()
    model.requires_grad_(False)
    data = extract_nequip_data(model, [1, 8], num_spline_points=1024)
    transforms = basic_transforms(
        model.metadata, cutoff, species, {s: s for s in species}
    )
    return data, NequIPCalculator(model=model, device="cpu", transforms=transforms)


def generate(output, family, name):
    with TemporaryDirectory(dir=output) as folder:
        tmp = Path(folder)
        if family == "nequip":
            data, reference = nequip(name)
        else:
            data, reference = mace(name, tmp / "model.pt")
        with (tmp / f"{name}.json").open("w") as stream:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        if reference is not None:
            atoms = water(n=2)
            atoms.calc = reference
            energy, forces = atoms.get_potential_energy(), atoms.get_forces()
            stress = (
                calculate_numerical_stress(atoms, eps=1e-5)
                if family == "polar"
                else atoms.get_stress()
            )
            np.savez(
                tmp / f"{name}.npz",
                energy=energy,
                forces=forces,
                stress=stress,
                cell=atoms.cell.array,
                positions=atoms.positions,
                numbers=atoms.numbers,
            )
            (tmp / f"{name}.npz").replace(output / f"{name}.npz")
        destination = output / f"{name}.json"
        (tmp / destination.name).replace(destination)
        print(destination, flush=True)


if __name__ == "__main__":
    cases = {
        "mace": ["mace-medium"],
        "polar": ["polar", "polar-wide"],
        "nequip": ["S", "M", "L", "XL", "S-zbl"],
    }
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "output", type=Path, help="directory for generated JSONs and FP64 references"
    )
    parser.add_argument("family", choices=cases)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(4)
    for label in cases[args.family]:
        for suffix in (".json", ".npz"):
            target = args.output / (label + suffix)
            if target.exists():
                parser.error(f"{target} already exists. Choose a new output directory.")
        generate(args.output, args.family, label)
