# Symmetrix on Apple Silicon

Use the same Symmetrix v3 JSON for [ASE](#ase) and [LAMMPS](#lammps).
Inference needs neither PyTorch nor TurboMACE. Metal requires an Apple GPU
with unified memory and Metal Performance Shaders. Select it explicitly.
Unsupported devices, models and precisions raise errors.

## Build from source

Start at the repository root on an arm64 Mac with Xcode Command Line Tools
(`xcode-select --install`) and arm64 Conda. Tested with macOS 15.8.1,
Apple Clang 17 and Python 3.12. Fetch the dependencies from a Git checkout.

```bash
git submodule update --init --recursive --depth 1 -- \
  libsymmetrix/external/gpu-lite libsymmetrix/external/json \
  libsymmetrix/external/sphericart symmetrix/external/pybind11
conda env create -f environment-apple.yml
conda activate symmetrix-apple
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export OMP_MAX_ACTIVE_LEVELS=1 VECLIB_MAXIMUM_THREADS=1
```

Keep one LLVM OpenMP runtime and adjust the thread count to your workload.
For standalone LAMMPS you can skip the Python installation below. Both
builds support `SYMMETRIX_METAL=OFF` for CPU only and use Accelerate for MACE.
Repeat the CMake flags when reinstalling with extras.

```bash
python -m pip install './symmetrix[test]' \
  -Ccmake.define.SYMMETRIX_KOKKOS=OFF \
  -Ccmake.define.CMAKE_CUDA_COMPILER=OFF \
  -Ccmake.define.SYMMETRIX_ACCELERATE=ON \
  -Ccmake.define.SYMMETRIX_METAL=ON
python -m pip check
```

## Supported models

| ASE calculator | LAMMPS CPU FP64 | LAMMPS Metal FP32 |
|---|---|---|
| `MACEFoundation` | `symmetrix/mace/foundation` | `symmetrix/mace/foundation/metal` |
| `NequIPFoundation` | `symmetrix/nequip/foundation` | `symmetrix/nequip/foundation/metal` |
| `MACEPolar` | `symmetrix/mace/polar direct` | `symmetrix/mace/polar/metal` |

MACE and NequIP also support CPU FP32 (append `/float32` in LAMMPS),
molecules and partial periodicity. All return total and atomic energies
and forces. Use full periodicity for stress.

- **MACE** supports unordered pairs with channels/hidden L of 96/0, 128/0,
  128/1, 128/2, 224/2 or 256/1 and gated 128/1 with 512 node channels
  and ordered pairs. The padded first-layer basis width must be 32, 64 or 96.
- **NequIP** supports degrees up to four, one parity per degree and matrix
  dimensions divisible by 16. Set `SYMMETRIX_NEQUIP_PRECISE=1` for NequIP-OAM
  M, L and XL to reduce atomic energy errors on CPU FP32 and Metal.
- **PolarMACE** supports the two-update scalar/vector model. Use **fixed,
  fully periodic cells**. Modes crossing the reciprocal cutoff under strain
  can cause energy jumps even in FP64. External fields and dipoles are unsupported.
  Charge in elementary charges and spin multiplicity default to 0 and 1.
  ASE `atoms.info["charge"]` and `atoms.info["spin"]` override calculator defaults.

## ASE

```python
from ase.io import read
from symmetrix.experimental import MACEFoundation

atoms = read("structure.xyz")
atoms.calc = MACEFoundation("model.json", device="metal", dtype="float32", skin=0.5)
print(atoms.get_potential_energy(), atoms.get_forces())  # eV, eV/Å
if atoms.pbc.all():
    print(atoms.get_stress())  # eV/Å³
```

Use `device="cpu", dtype="float64"` as a reference. For NequIP substitute
`NequIPFoundation`. For `MACEPolar` replace `skin` with `charge=0, spin=1`.

### Convert and check MACE-MP-0 medium

Use [trusted checkpoints](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0)
under their licences. Use the same Symmetrix revision for [conversion](../symmetrix/README.md#generating-symmetrix-json-model-files)
and inference. Limit the element list because table size grows quadratically.
The SrTiO₃ export below needs about 430 MB.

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

The [example](../symmetrix/examples/metal_smoke.py) compares CPU FP64 and Metal
on 40 distorted SrTiO₃ atoms or a structure passed as a second argument.
It checks maximum errors of 10⁻⁵ eV per atom and per site, 10⁻³ eV/Å for
forces and 10⁻⁴ eV/Å³ for stress. Check conversion separately against the
original framework and test timestep convergence and drift before long runs.

For a PolarMACE checkpoint, install the electrostatics dependency from the
[integration tests](#integration-tests) and use `symmetrix_extract_mace`.
For NequIP, use the separate NequIP environment from that section and run
`symmetrix_extract_nequip --model model.nequip.zip --chemical-symbols H O -o nequip.json`.

## LAMMPS

After [setup](#build-from-source), use paths without spaces. The
[installer](../pair_symmetrix/install.sh) modifies LAMMPS and links to
Symmetrix, so use a fresh tree and keep both checkouts. For CPU only
set `mode=cpu` and `gpu=OFF`.

```bash
WORK="$PWD/build/lammps-apple"
mkdir -p "$WORK/src"
git init -q "$WORK/upstream"
git -C "$WORK/upstream" fetch --depth 1 https://github.com/lammps/lammps.git \
  e6dfbdf57ff6e320d50da6c8da4c0c97a7a9a5db
git -C "$WORK/upstream" archive FETCH_HEAD | tar -xf - -C "$WORK/src"
bash pair_symmetrix/install.sh "$WORK/src"
mode=metal
gpu=ON
cmake -S "$WORK/src/cmake" -B "$WORK/build-$mode" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_INSTALL_RPATH="$CONDA_PREFIX/lib;@loader_path" \
  -DBUILD_SHARED_LIBS=ON -DBUILD_MPI=OFF -DBUILD_OMP=ON \
  -DOpenMP_ROOT="$CONDA_PREFIX" -DPKG_KSPACE=ON -DFFT=KISS \
  -DPKG_KOKKOS=OFF -DSYMMETRIX_KOKKOS=OFF -DDOWNLOAD_POTENTIALS=OFF \
  -DSYMMETRIX_ACCELERATE=ON -DSYMMETRIX_METAL="$gpu"
cmake --build "$WORK/build-$mode" -j 4
LMP="$WORK/build-$mode/lmp"
"$LMP" -h | grep symmetrix
```

The [SrTiO₃](../pair_symmetrix/examples/in.sto) and [water](../pair_symmetrix/examples/in.water)
inputs run five NVE steps. Supply JSON files covering Sr/Ti/O or H/O,
respectively. Pass `-var steps 0` for one evaluation. Substitute the CPU
styles from the table for CPU runs.

```bash
examples=pair_symmetrix/examples
"$LMP" -in "$examples/in.sto" -var model models/medium-sto.json -var style symmetrix/mace/foundation/metal
"$LMP" -in "$examples/in.sto" -var model models/nequip-sto.json -var style symmetrix/nequip/foundation/metal
"$LMP" -in "$examples/in.water" -var model models/polar.json -var style 'symmetrix/mace/polar/metal charge 0 spin 1'
```

Use one MPI rank for Metal, `units metal`, `atom_modify map yes` before
box creation, `newton on` and `neigh_modify every 1 delay 0 check yes`.
List elements in atom type order. PolarMACE requires KSPACE but performs
its own electrostatics. Leave `kspace_style` unset. To match ASE CPU use
`direct` since the default LAMMPS CPU grid uses a different method.

Only global virials are available. For ASE stress, take configurational
pressure from `compute pconfig all pressure NULL pair`, reorder `xx yy zz xy xz yz`
to `xx yy zz yz xz xy` and divide by −1.6021765 × 10⁶ for this revision.
Compare in the same frame and match atomic energies (`pe/atom`) by atom ID.

## Tuning

Set environment variables before creating the calculator or starting LAMMPS.

- `SYMMETRIX_METAL_CONVOLUTION=auto` selects factored reverse convolution
  for MACE L=1. Force `classic` or `factored` for comparisons. Setting
  `SYMMETRIX_METAL_PARTS` (1–16) overrides this selection.
  `SYMMETRIX_METAL_GATHER=0` disables parallel force reduction.
- `SYMMETRIX_METAL_POLAR_PROJECTION=auto` selects direct sums or an FFT
  for forward projection. Use `direct` for reference. With `fft` (64³ or
  128³), the reverse pass still uses direct sums. Use `mesh` for matched
  particle-mesh forward and reverse passes (32³, 64³ or 128³). The
  grid must resolve the cell. Compare against direct sums for your system.
- For large PolarMACE cells try `SYMMETRIX_METAL_POLAR_MPS=1`,
  `SYMMETRIX_METAL_POLAR_TILED=1` and `SYMMETRIX_METAL_POLAR_GROUPED=1`.
  Keep `SYMMETRIX_METAL_POLAR_MEMORY=stream` (default) to bound angular
  scratch space. For ASE set `SYMMETRIX_METAL_POLAR_SKIN=0.25` to reuse
  neighbours (default 0 Å). For LAMMPS use `neighbor 0.25 bin`.
- `SYMMETRIX_METAL_PROFILE=1` adds synchronization. Use separate timing
  runs. Inspect `atoms.calc.evaluator.profile` for stage times and
  peak allocations (`peak_metal_allocated_bytes` for MACE, `peak_metal_bytes`
  for NequIP and PolarMACE). Unified memory overlaps process RSS. In LAMMPS,
  `lmp.extract_pair("symmetrix_metal")` returns 1 after a Metal evaluation.
  Check `symmetrix_lammps_grid` before reporting CPU mesh timings.

## Integration tests

[Hosted builds](../.github/workflows/apple-metal.yml) first check both
installations without PyTorch. They then compare MACE-MP-0 medium against
PyTorch FP64 on CPU and on Metal when available. Use `-rs` to check which
cases were skipped. A CPU build or a runner without a GPU cannot verify Metal.

### Trained models

Run the existing framework comparisons with trusted checkpoints that support H and O.
Use the MACE environment above with the electrostatics dependency below for
PolarMACE, and the separate NequIP environment below for NequIP.
Each test exports its own H/O JSON. Without local overrides, the MACE and
NequIP tests fetch their upstream defaults and the PolarMACE comparisons skip.

```bash
# In the MACE environment
export SYMMETRIX_MACE_MODEL="$PWD/models/mace-mp-0-medium.model"
export SYMMETRIX_POLAR_MODEL="$PWD/models/MACE-POLAR-1-M.model"
python -m pytest -q -rs symmetrix/test/test_{mace_foundation,mace_polar}.py -k 'not cuda'

# In the NequIP environment
export SYMMETRIX_NEQUIP_MODEL="$PWD/models/NequIP-OAM-S-0.1.nequip.zip"
python -m pytest -q -rs symmetrix/test/test_nequip_foundation.py -k 'not cuda'
```

Homebrew builds can link to an absolute `libomp.dylib` path. Loading that
library alongside PyTorch's copy can crash checkpoint conversion. For a
process that imports both packages, use PyTorch's OpenMP runtime as in
the macOS workflow. The Conda build above already prefers this runtime.

```bash
torch_lib="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')"
DYLD_LIBRARY_PATH="$torch_lib" python -m pytest -q -rs symmetrix/test/test_mace_foundation.py -k 'not cuda'
```

### Kernel and neighbour-list checks

The [fixture generator](../symmetrix/test/generate_metal_fixtures.py) needs about
1.2 GiB and an empty destination. These synthetic weights have no physical
meaning. NequIP needs a separate environment for its e3nn version.

```bash
python -m pip install torch==2.8.0 mace-torch==0.3.16 e3nn==0.4.4
python symmetrix/test/generate_metal_fixtures.py metal-fixtures mace
python -m pip install 'https://github.com/WillBaldwin0/graph_electrostatics/archive/66ef875.zip#sha256=571df2dc7ca30ca4e7ca492d32ab6a07a496c62bee497c8d61f6fd756e64768f'
python symmetrix/test/generate_metal_fixtures.py metal-fixtures polar
conda env create -n symmetrix-nequip -f environment-apple.yml
conda activate symmetrix-nequip
python -m pip install './symmetrix[test]' -Cbuild-dir=build/nequip \
  -Ccmake.define.SYMMETRIX_KOKKOS=OFF -Ccmake.define.CMAKE_CUDA_COMPILER=OFF \
  -Ccmake.define.SYMMETRIX_ACCELERATE=ON -Ccmake.define.SYMMETRIX_METAL=ON
python -m pip install torch==2.8.0 nequip==0.19.2 e3nn==0.6.0
python symmetrix/test/generate_metal_fixtures.py metal-fixtures nequip
conda activate symmetrix-apple
export SYMMETRIX_TEST_MP_MEDIUM="$PWD/metal-fixtures/mace-medium.json"
export SYMMETRIX_TEST_FAMILIES="$PWD/metal-fixtures"
python -m pytest -q -rs -k 'not presets' symmetrix/test/test_{mace_foundation_metal,metal_families}.py
```

For the optional [MACE presets](../symmetrix/test/test_mace_foundation_metal.py),
set `SYMMETRIX_TEST_PRESETS` to the parent of `pretrained/` and `generated/`
and omit `-k 'not presets'`. To compare LAMMPS with ASE, run once per
fresh build with the fixture variables and `WORK`, `mode` set as above.

```bash
mkdir -p "$WORK/py-$mode"
cp -R "$WORK/src/python/lammps" "$WORK/py-$mode/"
ln -s "$WORK/build-$mode/liblammps.dylib" "$WORK/py-$mode/lammps/liblammps.dylib"
export PYTHONPATH="$WORK/py-$mode"
export SYMMETRIX_TEST_LAMMPS="$mode"
python -m pytest -q -rs pair_symmetrix/test/test_apple.py
```

For the trained LAMMPS water cases, set `SYMMETRIX_TEST_LAMMPS=metal` and
use the Metal wrapper on `PYTHONPATH`. Run the following in each model's
environment with the corresponding checkpoint variable set. Point LAMMPS
at PyTorch's OpenMP runtime for this process to avoid loading two copies.

```bash
family=mace  # or nequip
DYLD_LIBRARY_PATH="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')" \
  python -m pytest -q -rs "pair_symmetrix/test/test_pair_symmetrix_${family}_foundation.py" -k metal
```

## Acknowledgements

We thank the [TurboMACE](https://github.com/SMTG-Bham/TurboMACE) developers
for their work on Apple Silicon. Their Metal backend informed our approach
to model-specific shader generation, fused spline evaluation and tensor
products, sender-ordered gradient accumulation, and the division of work
between FP64 CPU calculations and FP32 GPU kernels. Symmetrix uses its own
model format, compressed radial basis and polynomial contraction trees.
