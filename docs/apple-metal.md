# Running Symmetrix on Apple Silicon

For native LAMMPS simulations, see the [LAMMPS guide](lammps-apple.md).
Use this guide for the `apple-metal` branch of the ASE package. You need
an Apple Silicon Mac, the Xcode Command Line Tools and an arm64 Conda
installation. Check that `uname -m` prints `arm64` and that
`xcrun --find clang++` returns a path. Run `xcode-select --install` if
the tools are missing. The build was tested on macOS 15.8.1 with Apple
Clang 17 and Python 3.12.

## Build from source

Clone the branch and fetch the four submodules used by this build.
Run subsequent commands from the **repository root**, which contains
`environment-apple.yml`.

```bash
git clone --branch apple-metal --single-branch https://github.com/benshi97/symmetrix.git
cd symmetrix
git submodule update --init --recursive --depth 1 -- \
  libsymmetrix/external/gpu-lite libsymmetrix/external/json \
  libsymmetrix/external/sphericart symmetrix/external/pybind11

conda env create -f environment-apple.yml
conda activate symmetrix-apple
python -m pip install './symmetrix[test]' \
  -Ccmake.define.SYMMETRIX_KOKKOS=OFF \
  -Ccmake.define.CMAKE_CUDA_COMPILER=OFF \
  -Ccmake.define.SYMMETRIX_ACCELERATE=ON \
  -Ccmake.define.SYMMETRIX_METAL=ON
python -m pip check
python -c "from symmetrix import _mace_foundation, _nequip_foundation, _mace_polar_metal"
```

This includes the Accelerate CPU path and LLVM OpenMP. To build for CPU
only, change the last CMake flag to `-Ccmake.define.SYMMETRIX_METAL=OFF`
and omit `_mace_polar_metal` from the import check. Compiling MACE can take
several minutes. Add `-v` after `pip install` for progress, or set
`CMAKE_BUILD_PARALLEL_LEVEL=2` to limit build memory. For an editable
installation add `-e` before `'./symmetrix[test]'`. Repeat the flags when
rebuilding or installing extras.

Start with these thread settings in the shell where you run ASE. Tune the
thread count for your Mac and workload. The last two settings limit nested
parallelism.

```bash
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export OMP_MAX_ACTIVE_LEVELS=1 VECLIB_MAXIMUM_THREADS=1
```

## Check your first calculation

Inference requires a compatible Symmetrix v3 JSON. If you have an
Sr/Ti/O MACE foundation export, run the following command with its path.
Otherwise, [convert a checkpoint](#convert-mace-mp-0-medium) or
[generate synthetic test weights](metal-validation.md#generate-test-models).

```bash
python symmetrix/examples/metal_smoke.py models/medium-sto.json
```

The [example](../symmetrix/examples/metal_smoke.py) compares CPU FP64
and Metal FP32 on the same distorted 40-atom SrTiO₃ structure. It prints
maximum errors and exits unsuccessfully if any threshold is exceeded.
An experimental-interface warning is expected. For a different set of
elements, pass an ASE-readable structure as a second argument.

```bash
python symmetrix/examples/metal_smoke.py models/my-model.json structure.xyz
```

For your own calculations, attach the calculator to an ASE structure.
Use a checkpoint trained for the system. Stress requires full periodicity.

```python
from ase.io import read
from symmetrix.experimental import MACEFoundation

atoms = read("structure.xyz")
atoms.calc = MACEFoundation("models/my-model.json", device="metal",
                            dtype="float32", skin=0.5)
print(atoms.get_potential_energy())    # eV
print(atoms.get_forces())              # eV/Å
if atoms.pbc.all():
    print(atoms.get_stress())          # eV/Å³, ASE Voigt order
```

Use `device="cpu", dtype="float64"` for a reference. Metal requires
`float32` and raises an error if unavailable. See the [model guide](metal-reference.md)
for NequIP, PolarMACE and tuning.

## Convert MACE-MP-0 medium

Conversion needs PyTorch and the original model framework. The JSON can
then be used in a separate Symmetrix installation without PyTorch or
TurboMACE. Only load trusted checkpoints. Check each model's licence and
citation requirements before use or redistribution. Weights are distributed
separately by their authors.

This example downloads [MACE-MP-0](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0)
and checks its SHA-256 before loading it. Limit the export to the elements
you need. The number of radial tables grows quadratically with the element
count. The O/Ti/Sr JSON takes about 430 MB.

```bash
python -m pip install torch==2.8.0 mace-torch==0.3.16 e3nn==0.4.4
mkdir -p models
curl --fail --location --retry 2 --proto '=https' \
  https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model \
  -o models/mace-mp-0-medium.model &&
echo '01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845  models/mace-mp-0-medium.model' | shasum -a 256 -c - &&
symmetrix_extract_mace --model models/mace-mp-0-medium.model \
  --chemical-symbols O Ti Sr --output models/medium-sto.json &&
python symmetrix/examples/metal_smoke.py models/medium-sto.json
```

Use the same Symmetrix revision for conversion and inference. For PolarMACE,
install the [additional electrostatics dependency](metal-validation.md#generate-test-models)
and use `symmetrix_extract_mace` with your PolarMACE checkpoint. For
NequIP, use the [separate NequIP environment](metal-validation.md#nequip)
and run `symmetrix_extract_nequip --model model.nequip.zip --chemical-symbols H O -o nequip.json`.

## Troubleshooting

- **Missing submodule** — run the submodule command above in the clone.
  GitHub source archives omit submodule contents.
- **OpenMP library error** — activate the environment used to build the
  package. Check `conda list llvm-openmp` and rebuild in that environment.
  Keep a single OpenMP runtime in the process.
- **Metal module missing** — check `python -c "import symmetrix; print(symmetrix.__file__)"`
  and rebuild with Metal enabled. An import check verifies the binary.
  The example also exercises a physical GPU.
- **Unsupported model** — check the element selection, architecture, spline
  range and [supported layouts](metal-reference.md). Changing the file
  extension of a PyTorch checkpoint cannot convert it to JSON.
