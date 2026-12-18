# Checking the Apple build

Start with the [Mac installation](apple-metal.md) from the repository root.
There are three ways to check the package.

| Check | What you need | What it establishes |
|---|---|---|
| [Apple builds workflow](../.github/workflows/apple-metal.yml) | macOS compiler, CPU, no weights | CPU-only and Metal-enabled builds, imports, numerical helpers and input checks |
| [ASE example](../symmetrix/examples/metal_smoke.py) | Apple GPU and a compatible MACE JSON | CPU and GPU agreement for one geometry |
| [Integration tests](#run-the-integration-tests) | Apple GPU and local test models | Multiple models, neighbour updates, reverse kernels, electrostatics and buffer reuse |

Hosted builds do not need access to a physical GPU. A successful build
alone cannot verify shader execution. The tests below run on the device.
Generated weights have **no physical meaning**. Use trained models to assess
scientific accuracy for a specific system.

## Generate test models

The [generator](../symmetrix/test/generate_metal_fixtures.py) creates one
Sr/Ti/O MACE model, two H/O PolarMACE models and five H/O NequIP models.
The H/O models include FP64 reference arrays. Reserve about 1.2 GiB for
the final files plus temporary space. Use an empty output directory.
Existing files are protected from replacement.

### MACE and PolarMACE

Use the Symmetrix environment from the build guide or a separate copy for
conversion. If you only need the MACE check, stop after the example.

```bash
conda activate symmetrix-apple
python -m pip install torch==2.8.0 mace-torch==0.3.16 e3nn==0.4.4
python symmetrix/test/generate_metal_fixtures.py metal-fixtures mace
python symmetrix/examples/metal_smoke.py metal-fixtures/mace-medium.json

python -m pip install 'https://github.com/WillBaldwin0/graph_electrostatics/archive/66ef875.zip#sha256=571df2dc7ca30ca4e7ca492d32ab6a07a496c62bee497c8d61f6fd756e64768f'
python symmetrix/test/generate_metal_fixtures.py metal-fixtures polar
```

The pinned graph_electrostatics archive provides `graph_longrange` 0.4.0.
The reference stress for PolarMACE uses finite differences of the PyTorch
energy, including the cell dependence of the reciprocal terms.

### NequIP

NequIP uses a different e3nn version. Create a second environment and
use a separate CMake build directory to keep the Python installations
independent.

```bash
conda env create -n symmetrix-nequip -f environment-apple.yml
conda activate symmetrix-nequip
python -m pip install './symmetrix[test]' -Cbuild-dir=build/nequip \
  -Ccmake.define.SYMMETRIX_KOKKOS=OFF \
  -Ccmake.define.CMAKE_CUDA_COMPILER=OFF \
  -Ccmake.define.SYMMETRIX_ACCELERATE=ON \
  -Ccmake.define.SYMMETRIX_METAL=ON
python -m pip install torch==2.8.0 nequip==0.19.2 e3nn==0.6.0
python symmetrix/test/generate_metal_fixtures.py metal-fixtures nequip
conda activate symmetrix-apple
```

## Run the integration tests

Use the default tuning options and start with the thread settings in the
[installation guide](apple-metal.md). PyTorch can be absent when running
these tests. Pass both fixture variables to exercise all three families.

```bash
export SYMMETRIX_TEST_MP_MEDIUM="$PWD/metal-fixtures/mace-medium.json"
export SYMMETRIX_TEST_FAMILIES="$PWD/metal-fixtures"
python -m pytest -q -rs -k 'not presets' \
  symmetrix/test/test_mace_foundation_metal.py \
  symmetrix/test/test_metal_families.py \
  symmetrix/test/test_nequip_precise.py \
  symmetrix/test/test_polar_skin.py
```

With the generated models, expect 48 passes and 10 deselected preset
cases. Unset variables cause the corresponding integration tests to skip.
For a MACE-only run, use just the first file with `-k 'not presets'`.
You can also set `SYMMETRIX_TEST_MP_MEDIUM` to the [trained Sr/Ti/O
export](apple-metal.md#convert-mace-mp-0-medium) with a 6 Å cutoff.

The ten optional MACE preset checks use additional local Sr/Ti/O exports.
See [the parameter list](../symmetrix/test/test_mace_foundation_metal.py)
for filenames and expected layouts. Set `SYMMETRIX_TEST_PRESETS` to the
parent of `pretrained/` and `generated/` and remove `-k 'not presets'`
when those files are available.

## Interpreting differences

The ASE example checks maximum absolute errors against CPU FP64. To assess
conversion error, compare CPU FP64 separately with the original framework
on the same coordinates, cell, charge, spin and model head.

| Quantity | Example threshold |
|---|---:|
| Total energy divided by atom count | 10⁻⁵ eV/atom |
| Individual atomic energy | 10⁻⁵ eV |
| Force component | 10⁻³ eV/Å |
| Stress component for periodic systems | 10⁻⁴ eV/Å³ |

On the M4 Max, a distorted 40-atom SrTiO₃ example with MACE-MP-0 medium
gave differences of 7.69 × 10⁻⁸ eV/atom, 1.16 × 10⁻⁶ eV per site,
1.88 × 10⁻⁶ eV/Å per force component and 3.65 × 10⁻⁸ eV/Å³ per stress
component. Your results may vary with the hardware and compiler.

- For NequIP-OAM M, L and XL, default FP32 can exceed the atomic-energy
  threshold on both CPU and Metal. Set `SYMMETRIX_NEQUIP_PRECISE=1` before
  constructing the calculator when individual atomic energies matter.
- For MACE-POLAR-1, use **fixed, fully periodic cells**. A reciprocal mode
  crossing the cutoff can cause a discontinuity under strain, including in
  the original FP64 model. Compare direct and mesh results for your cell.
- Check time-step convergence and energy drift before long trajectories.
  An agreement test on a single structure cannot establish MD stability.

## PolarMACE capacity on one Mac

At [be5ee3c](https://github.com/benshi97/symmetrix/commit/be5ee3c09d8a416a5aa1a0d67f8f837757e5ab02)
on an M4 Max with 64 GiB and macOS 15.8.1, the [mesh and dense layer
options](metal-reference.md#electrostatic-projection) with the default
`stream` workspace passed 61 trained MACE-POLAR-1 medium H/C/O frames.
Maximum errors against PyTorch FP64 were 1.40 × 10⁻⁸ eV/atom,
2.01 × 10⁻⁵ eV/Å for forces and 9.10 × 10⁻⁸ eV/Å³ for stress.

In a separate fixed-cell capacity test, 6,826 waters and one CO molecule
(20,480 atoms) completed 155 ASE Velocity Verlet steps at 0.5 fs with
12 OpenMP threads. Peak sampled Metal allocation was 16.82 GB. The median
of three 50-step block averages was 1.695 s/step after five warm-up steps.
These timings exclude loading and compilation. The 77.5 fs run measures
capacity and throughput only. Peak Metal allocation and process RSS overlap
in unified memory.
