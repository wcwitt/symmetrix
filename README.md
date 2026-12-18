# Symmetrix on Apple Silicon

This `apple-metal` branch of [Symmetrix](https://github.com/wcwitt/symmetrix)
adds native Metal inference to ASE and LAMMPS for MACE, NequIP and PolarMACE.
It also supports Apple Accelerate for MACE CPU calculations and LLVM OpenMP
for multicore execution.

**[Run with ASE](docs/apple-metal.md)** ·
**[Build and run LAMMPS](docs/lammps-apple.md)** ·
[Supported models and tuning](docs/metal-reference.md) ·
[Tests and validation](docs/metal-validation.md)

| Model family | ASE calculator | CPU | Apple GPU |
|---|---|---|---|
| MACE foundation models | `MACEFoundation` | FP32, FP64 | FP32 |
| NequIP foundation models | `NequIPFoundation` | FP32, FP64 | FP32 |
| PolarMACE | `MACEPolar` | FP64 | FP32, fully periodic cells |

The calculators read Symmetrix v3 JSON and return total and atomic energies,
forces and stress for fully periodic cells. MACE and NequIP also support
molecules and partial periodicity. Model conversion uses the original
framework. Inference runs without PyTorch or TurboMACE.

```python
from ase.io import read
from symmetrix.experimental import MACEFoundation

atoms = read("structure.xyz")
atoms.calc = MACEFoundation("model.json", device="metal", dtype="float32")
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

Choose a compatible JSON export for the elements in your ASE `atoms`.
The [example](symmetrix/examples/metal_smoke.py) compares CPU FP64 and
Metal FP32 on the same structure. Check your model and system before
production simulations.

For LAMMPS, use one MPI rank and select the Metal pair style explicitly.
The [SrTiO₃](pair_symmetrix/examples/in.sto) and
[water](pair_symmetrix/examples/in.water) inputs run directly with the
[native executable](docs/lammps-apple.md). PolarMACE requires KSPACE and
fully periodic cells. Use fixed cells for PolarMACE simulations.

## Other platforms and development

The project implements functions equivariant under translation, rotation,
inversion and particle exchange. See the [Python package](symmetrix/README.md)
for general CPU, CUDA and Kokkos instructions, and
[the LAMMPS package](pair_symmetrix/README.md) for pair styles.

### Development setup

For Metal development, follow the [Mac build instructions](docs/apple-metal.md#build-from-source).
For the default build, initialise all submodules and install the test dependencies.

```bash
git submodule update --init --recursive
uv venv
source .venv/bin/activate
uv pip install -e "./symmetrix[test]"
```

Run Python formatting and lint checks with `uvx pre-commit run --all-files`.

### Citing Symmetrix

The earliest `symmetrix` results are reported in:
* D. P. Kovács, J. H. Moore, N. J. Browning, I. Batatia, J. T. Horton, Y. Pu, V. Kapil, W. C. Witt, I.-B. Magdău, D. J. Cole, G. Csányi, "MACE-OFF: Short-Range Transferable Machine Learning Force Fields for Organic Molecules", _Journal of the American Chemical Society_ **147**, 17598 (2025). [[arxiv]](https://arxiv.org/abs/2312.15211) [[journal]](https://doi.org/10.1021/jacs.4c07099)

Subsequent performance improvements are reported in:
* I. Batatia, P. Benner, Y. Chiang, A. M. Elena, D. P. Kovács, J. Riebesell, ...+78 others..., W. C. Witt, T. Wolf, F. Zills, G. Csányi, "A foundation model for atomistic materials chemistry," _Journal of Chemical Physics_ **163**, 184110 (2025). [[arxiv]](https://arxiv.org/abs/2401.00096) [[journal]](https://doi.org/10.1063/5.0297006)

Please cite these papers when using `symmetrix`.

Beginning with version 0.2.0, the radial splines are evaluated directly inside the tensor product kernels, taking inspiration from the Symmetrix-XL fork:
* L. Fu, Z. Feng, Y. Li, H. Du, X. He, J. Wu, K. Bao, Y. Zhang, Z. Deng, Z. Lu, B. Zhu, "Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models," arXiv:2610.01036 (2026). [[arxiv]](https://arxiv.org/abs/2610.01036)

### Licensing

The default license for this project is the [MIT License](./LICENSE).

The `pair_symmetrix` subdirectory, which enables integration with LAMMPS,
is licensed under the [GNU General Public License (GPLv2)](pair_symmetrix/LICENSE)
to maintain consistency with LAMMPS.

### Acknowledgements

[TurboMACE](https://github.com/SMTG-Bham/TurboMACE) served as a design
reference for Apple GPU execution and a performance comparison for MACE.

An early phase of this project, leading to the Kokkos-based MACE implementation, was supported by the Schmidt Sciences Virtual Institute for Scientific Software (VISS). This engagement involved key contributions from Dave Brownell and Ketan Bhardwaj of the Center for Scientific and Software Engineering at Georgia Tech.
