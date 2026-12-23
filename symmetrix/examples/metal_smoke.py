"""Compare MACEFoundation on CPU (FP64) and Apple Metal (FP32) using ASE."""

import argparse

import numpy as np
from ase import Atoms
from ase.io import read

from symmetrix.experimental import MACEFoundation


def strontium_titanate():
    atoms = Atoms(
        "SrTiO3",
        cell=[3.905] * 3,
        pbc=True,
        scaled_positions=[
            (0, 0, 0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0),
            (0, 0.5, 0.5),
            (0.5, 0, 0.5),
        ],
    ).repeat(2)
    atoms.rattle(stdev=0.03, seed=42)  # Break symmetry so forces are nonzero.
    return atoms


def check(label, reference, result, tolerance):
    error = np.max(np.abs(reference - result))
    print(f"{label:24s} {error:.3e}  (limit {tolerance:.0e})")
    if not np.isfinite(error) or error > tolerance:
        raise SystemExit(f"FAIL — {label} outside tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Symmetrix version 3 MACEFoundation JSON")
    parser.add_argument(
        "structure",
        nargs="?",
        help="ASE-readable structure (default is 40-atom SrTiO3)",
    )
    args = parser.parse_args()
    cpu = read(args.structure) if args.structure else strontium_titanate()
    metal = cpu.copy()
    cpu.calc = MACEFoundation(args.model, device="cpu", dtype="float64")
    metal.calc = MACEFoundation(args.model, device="metal", dtype="float32")
    n = len(cpu)
    print(f"Maximum absolute differences for {n} atoms")
    check(
        "Atomic energy (eV)",
        cpu.get_potential_energies(),
        metal.get_potential_energies(),
        1e-5,
    )
    check(
        "Energy per atom (eV)",
        cpu.get_potential_energy() / n,
        metal.get_potential_energy() / n,
        1e-5,
    )
    check("Force (eV/Å)", cpu.get_forces(), metal.get_forces(), 1e-3)
    if cpu.pbc.all():
        check("Stress (eV/Å³)", cpu.get_stress(), metal.get_stress(), 1e-4)
    print("PASS")


if __name__ == "__main__":
    main()
