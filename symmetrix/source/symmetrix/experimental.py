import os
import warnings

import numpy as np
from ase.calculators.calculator import BaseCalculator, all_changes


class MACEFoundation(BaseCalculator):
    """Evaluate a version-3 MACE foundation JSON with analytic forces.

    CPU supports float32 and float64. On Apple Silicon, a build with
    SYMMETRIX_METAL=ON supports device="metal", dtype="float32" for the
    compiled presets with padded basis widths 32, 64 or 96. Density scaling
    and ZBL are optional. The gated 128/1 preset uses 512 node channels
    and ordered pairs. The other presets use unordered pairs.
    The neighbor list skin is in angstroms.
    Stress is returned for fully periodic cells.
    """

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, model_file, device="cuda", dtype="float64", skin=1.0):
        from ._mace_foundation import MACEFoundation as Evaluator

        warnings.warn(
            "MACEFoundation is experimental: its interface, model format and results may "
            "change between releases",
            stacklevel=2,
        )
        BaseCalculator.__init__(self)
        self.evaluator = Evaluator(str(model_file), device, dtype, skin)

    def get_spin_polarized(self):
        return False

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        if atoms is not None:
            self.atoms = atoms.copy()
        a = self.atoms
        energy, forces, virial, energies = self.evaluator.compute(
            a.positions, a.numbers, a.cell.array, a.pbc, "energies" in properties
        )
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}
        if energies is not None:
            self.results["energies"] = energies
        if a.pbc.all():
            self.results["stress"] = _stress(virial, a)


class NequIPFoundation(BaseCalculator):
    """NequIP v3 inference on CPU, CUDA or Apple Metal (float32).

    Set SYMMETRIX_NEQUIP_PRECISE=1 before construction to reduce rounding
    error in FP32 site energies. Forward neighbour and dense sums use FP64
    accumulators on CPU and compensated FP32 sums on Metal. This can reduce
    throughput. CPU FP64, CUDA and the reverse kernels are unchanged.
    """

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, model_file, device="cuda", dtype="float64", skin=1.0):
        from ._nequip_foundation import NequIPFoundation as Evaluator

        warnings.warn(
            "NequIPFoundation is experimental: its interface, model format and results may "
            "change between releases",
            stacklevel=2,
        )
        BaseCalculator.__init__(self)
        self.evaluator = Evaluator(str(model_file), device, dtype, skin)

    def get_spin_polarized(self):
        return False

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        if atoms is not None:
            self.atoms = atoms.copy()
        a = self.atoms
        energy, forces, virial, energies = self.evaluator.compute(
            a.positions, a.numbers, a.cell.array, a.pbc, "energies" in properties
        )
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}
        if energies is not None:
            self.results["energies"] = energies
        if a.pbc.all():
            self.results["stress"] = _stress(virial, a)


class MACEPolar(BaseCalculator):
    """PolarMACE models in ASE with reciprocal-space electrostatics.

    Parameters
    ----------
    model_file: str
        Symmetrix JSON of a PolarMACE model, from symmetrix_extract_mace.
    device: "cpu", "metal" or "cuda"
        "metal" requires a SYMMETRIX_METAL build on Apple Silicon and float32.
        Only zero external electric field is supported on Metal.
        "cuda" requires a build that found CUDA and supports MACE-POLAR-1's tensor products only.
    dtype: "float64", "float32" or "float32-mixed"
        "float64" on the CPU; "float32" (default) or "float32-mixed" (fp16 tensor-core GEMMs to float32 accuracy) on
        CUDA. Metal uses float32.
    charge, spin: float
        Total charge and spin multiplicity used when atoms.info has no "charge" or "spin".

    The cell must be periodic in all three directions. Metal caches the
    reciprocal basis until the cell changes. Set the following environment
    variables before constructing the calculator to select experimental paths.

    SYMMETRIX_METAL_POLAR_PROJECTION selects "auto" (default), "direct",
    "fft" or "mesh". Auto chooses between direct sums and an FFT for forward
    projection only. Mesh uses a grid for structure factors and adjoints too.
    SYMMETRIX_METAL_POLAR_TILED=1 shares dense weights across four atoms and
    accumulates rounding residuals separately. This can slow small systems.
    SYMMETRIX_METAL_POLAR_MPS=1 uses three split-precision matrix products
    for eligible dense layers, taking precedence over tiling for those layers.
    SYMMETRIX_METAL_POLAR_GROUPED=1 generates specialized kernels for the
    second-layer forward tensor product using the model's angular couplings.
    SYMMETRIX_METAL_POLAR_MEMORY selects "stream" (default, bounded angular
    scratch and shared tensor storage) or "classic" (full reference tape).
    Intermediate modes "compact", "pool", "live" and "prune" are for profiling.
    SYMMETRIX_METAL_POLAR_SKIN sets the neighbor skin in angstroms. A positive
    value reuses a padded list until the cell or atom count changes or an
    atom moves half the skin. Zero (default) rebuilds the list on every call.
    """

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, model_file, device="cuda", dtype=None, charge=0.0, spin=1.0):
        from ._mace_foundation import neighbor_list

        warnings.warn(
            "MACEPolar is experimental: its interface, model format and results may "
            "change between releases",
            stacklevel=2,
        )
        BaseCalculator.__init__(self)
        self._skin = 0.0
        self._candidates = None
        if device == "cpu":
            dtype = dtype or "float64"
            if dtype != "float64":
                raise ValueError(f"dtype must be 'float64' on the CPU, not '{dtype}'")
            from .symmetrix import MACEPolar as Evaluator

            self.evaluator = Evaluator(str(model_file))
        elif device == "metal":
            if dtype is not None and dtype != "float32":
                raise ValueError("MACEPolar on Metal requires float32")
            try:
                self._skin = float(os.getenv("SYMMETRIX_METAL_POLAR_SKIN", "0"))
            except ValueError as exc:
                raise ValueError(
                    "SYMMETRIX_METAL_POLAR_SKIN must be a distance in angstroms"
                ) from exc
            if not np.isfinite(self._skin) or self._skin < 0:
                raise ValueError(
                    "SYMMETRIX_METAL_POLAR_SKIN must be finite and nonnegative"
                )
            try:
                from ._mace_polar_metal import MACEPolarMetal
            except ImportError as e:
                raise RuntimeError(
                    "cannot load MACEPolar Metal, build with SYMMETRIX_METAL=ON"
                ) from e
            self.evaluator = MACEPolarMetal(str(model_file))
        elif device == "cuda":
            dtype = dtype or "float32"
            if dtype not in ("float32", "float32-mixed"):
                raise ValueError(
                    f"dtype must be 'float32' or 'float32-mixed' on the GPU, not '{dtype}'"
                )
            try:
                from ._mace_polar import MACEPolarCuda
            except ImportError as e:
                raise RuntimeError(
                    "cannot import the GPU evaluator: symmetrix was built without CUDA, or its CUDA libraries "
                    "cannot be loaded"
                ) from e
            self.evaluator = MACEPolarCuda(str(model_file), dtype == "float32-mixed")
        else:
            raise ValueError(f"device must be 'cpu', 'metal' or 'cuda', not '{device}'")
        self._neighbor_list = neighbor_list
        self._on_cpu = device == "cpu"
        self._on_metal = device == "metal"
        self._model_numbers = [int(z) for z in self.evaluator.atomic_numbers]
        self._types = np.full(119, -1, dtype=np.int32)
        self._types[self._model_numbers] = np.arange(
            len(self._model_numbers), dtype=np.int32
        )
        self.charge, self.spin = float(charge), float(spin)

    def get_spin_polarized(self):
        return False

    def _check_external_field(self, atoms):
        if self._on_metal and np.any(atoms.info.get("external_field", 0.0)):
            raise ValueError("MACEPolar on Metal requires a zero external field")

    def total_charge_spin(self, atoms):
        return float(atoms.info.get("charge", self.charge)), float(
            atoms.info.get("spin", self.spin)
        )

    def check_state(self, atoms, tol=1e-15):
        # ASE caches the incoming atoms before calling calculate().
        self._check_external_field(atoms)
        changes = super().check_state(atoms, tol)
        if self.atoms is not None and self.total_charge_spin(
            atoms
        ) != self.total_charge_spin(self.atoms):
            changes.append("info")
        return changes

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        # Direct calls bypass check_state().
        self._check_external_field(self.atoms if atoms is None else atoms)
        if atoms is not None:
            self.atoms = atoms.copy()
        a = self.atoms
        if not a.pbc.all():
            raise ValueError(
                "MACEPolar needs a cell periodic in all three directions: its electrostatics are k-space sums"
            )
        if not abs(np.linalg.det(a.cell.array)) > 0:
            raise ValueError("MACEPolar needs a cell with nonzero volume")
        numbers = np.asarray(a.numbers)
        if (
            numbers.min(initial=1) < 1
            or numbers.max(initial=1) > 118
            or (self._types[numbers] < 0).any()
        ):
            missing = sorted(set(numbers.tolist()) - set(self._model_numbers))
            raise ValueError(
                f"atomic numbers {missing} are not in the model, which has {self._model_numbers}"
            )
        energies, forces, virial = self._compute(
            a.positions, self._types[numbers], a.cell.array, *self.total_charge_spin(a)
        )
        energy = float(np.sum(energies))
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "energies": energies,
            "forces": forces,
            "stress": _stress(virial, a),
        }

    def _edges(self, x, cell):
        cutoff = float(self.evaluator.r_cut)
        cached = self._candidates
        if cached is not None:
            ref, box, i, j, shifts = cached
            if x.shape != ref.shape or not np.array_equal(cell, box):
                cached = None
            else:
                delta = x - ref
                if (
                    4 * np.max(np.einsum("ij,ij->i", delta, delta), initial=0)
                    >= self._skin**2
                ):
                    cached = None
        if cached is None:
            i, j, S = self._neighbor_list(
                x, cell, np.ones(3, dtype=bool), cutoff + self._skin
            )
            i = np.asarray(i, dtype=np.int64)
            j = np.ascontiguousarray(j, dtype=np.int32)
            shifts = np.asarray(S, dtype=np.float64) @ cell
            if self._skin:
                # Species are looked up on every call and never part of the list.
                self._candidates = x.copy(), cell.copy(), i, j, shifts
        xyz = x.take(j, axis=0) - x.take(i, axis=0) + shifts
        r2 = np.einsum("ij,ij->i", xyz, xyz)
        if self._skin:
            active = np.flatnonzero(r2 < cutoff * cutoff)
            i, j, xyz, r2 = i[active], j[active], xyz.take(active, axis=0), r2[active]
        return i, j, xyz, np.sqrt(r2)

    def _compute(self, positions, node_types, cell, total_charge, total_spin):
        """energies of the nodes (eV), forces (eV/A) and virial (eV, LAMMPS order) of the atoms at positions (A)"""
        x = np.ascontiguousarray(positions, dtype=np.float64)
        cell = np.ascontiguousarray(cell, dtype=np.float64)
        node_types = np.ascontiguousarray(node_types, dtype=np.int32)
        n = len(x)
        i, j, xyz, r = self._edges(x, cell)
        num_neigh = np.bincount(i, minlength=n).astype(np.int32)
        neigh_types = np.ascontiguousarray(node_types[j])
        E = len(r)
        evaluator = self.evaluator
        if self._on_cpu:
            evaluator.compute_node_energies_forces(
                n,
                node_types,
                num_neigh,
                j,
                neigh_types,
                xyz.ravel(),
                r,
                x.ravel(),
                cell.ravel(),
                float(total_charge),
                float(total_spin),
            )
            energies = np.asarray(evaluator.node_energies)[:n]
            node_forces = np.asarray(evaluator.node_forces)[: 3 * E].reshape(E, 3)
            position_forces = np.asarray(evaluator.position_forces)[: 3 * n].reshape(
                n, 3
            )
            virial = np.asarray(evaluator.virial)
        else:
            energies, node_forces, position_forces, virial = evaluator.compute(
                node_types,
                num_neigh,
                j,
                neigh_types,
                xyz,
                r,
                x,
                cell,
                float(total_charge),
                float(total_spin),
            )
        # node_forces[ij] acts on j and, opposite, on i; position_forces are the electrostatic forces on the nodes
        forces = np.array(position_forces, dtype=np.float64)
        for c in range(3):
            forces[:, c] += np.bincount(j, weights=node_forces[:, c], minlength=n)
            forces[:, c] -= np.bincount(i, weights=node_forces[:, c], minlength=n)
        return (
            np.array(energies, dtype=np.float64),
            forces,
            np.array(virial, dtype=np.float64),
        )


def _stress(virial, atoms):
    """ASE stress (Voigt order xx yy zz yz xz xy) from a virial in LAMMPS order xx yy zz xy xz yz"""
    return -virial[[0, 1, 2, 5, 4, 3]] / atoms.get_volume()
