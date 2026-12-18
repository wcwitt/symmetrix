# LAMMPS on Apple Silicon

Use a native LAMMPS executable to run Symmetrix v3 JSON models. The
Metal styles use one process, one Apple GPU and LAMMPS neighbour lists.
The CPU styles use OpenMP and, for MACE foundation models, Accelerate.
The executable runs without ASE, PyTorch or a Python interpreter.

| Family | CPU FP64 | Metal FP32 |
|---|---|---|
| MACE | `symmetrix/mace/foundation` | `symmetrix/mace/foundation/metal` |
| NequIP | `symmetrix/nequip/foundation` | `symmetrix/nequip/foundation/metal` |
| PolarMACE | `symmetrix/mace/polar direct` | `symmetrix/mace/polar/metal` |

Append `/float32` to either CPU foundation style for FP32. PolarMACE uses
FP64 on the CPU. Its `direct` option matches the ASE CPU electrostatics.
Omitting `direct` selects LAMMPS grid electrostatics, which can fall back
to direct sums for a small cell. This is a separate numerical method.

## Build the executable

Start in the root of the `apple-metal` branch on an arm64 Mac with Xcode
Command Line Tools. Use paths without spaces for both source trees.
Follow the [Mac setup](apple-metal.md#build-from-source) through Conda
activation, including the submodule step. Install the Python package too
if you want to convert models or run the comparison tests.

The [installer](../pair_symmetrix/install.sh) changes the target LAMMPS
CMake file and links source files from this checkout. Keep the checkout
in place. These commands create a separate source tree from the
[reference LAMMPS revision](https://github.com/lammps/lammps/commit/e6dfbdf57ff6e320d50da6c8da4c0c97a7a9a5db).
Use a fresh directory for each source installation.

```bash
conda activate symmetrix-apple
export WORK="$PWD/build/lammps-apple"
mkdir -p "$WORK/src"
git init -q "$WORK/upstream"
git -C "$WORK/upstream" fetch --depth 1 https://github.com/lammps/lammps.git \
  e6dfbdf57ff6e320d50da6c8da4c0c97a7a9a5db
git -C "$WORK/upstream" archive FETCH_HEAD | tar -xf - -C "$WORK/src"
bash pair_symmetrix/install.sh "$WORK/src"
```

If you already have the desired LAMMPS revision locally, use
`git -C /path/to/lammps archive HEAD | tar -xf - -C "$WORK/src"`
in place of the Git initialisation, fetch and archive above.

Build with Metal and CPU enabled. For a CPU-only build set `mode=cpu`
and `gpu=OFF` before running the same CMake commands. The two builds
can share the staged source tree. KSPACE is required for PolarMACE.

```bash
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
export LMP="$WORK/build-$mode/lmp"
export OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1
export OMP_WAIT_POLICY=PASSIVE VECLIB_MAXIMUM_THREADS=1
"$LMP" -h | grep symmetrix
```

Check that the requested pair styles appear. The first calculation also
checks GPU access and compiles model-specific Metal shaders. If Metal
is unavailable, select the CPU style explicitly.

## Try a short run

The examples build their own cells, assign 300 K initial velocities and
run five NVE steps. Pass `-var steps 0` for a single force evaluation.
Use a trusted JSON export that covers all elements in the input, in the
order specified by `pair_coeff` for LAMMPS atom types. Replace the sample
model paths below with yours. See [model conversion](apple-metal.md#convert-mace-mp-0-medium)
and the [supported layouts](metal-reference.md).

The [SrTiO3 input](../pair_symmetrix/examples/in.sto) uses 40 atoms, a
1 fs timestep and a 0.5 Å skin. Select a foundation model with Sr, Ti
and O. For NequIP-OAM M, L and XL, set `SYMMETRIX_NEQUIP_PRECISE=1`
for stricter FP32 atomic-energy accuracy in both LAMMPS and ASE.

```bash
examples=pair_symmetrix/examples

"$LMP" -log none -in "$examples/in.sto" -var model models/medium-sto.json \
  -var style symmetrix/mace/foundation/metal
"$LMP" -log none -in "$examples/in.sto" -var model models/medium-sto.json \
  -var style symmetrix/mace/foundation

"$LMP" -log none -in "$examples/in.sto" -var model models/nequip-sto.json \
  -var style symmetrix/nequip/foundation/metal
"$LMP" -log none -in "$examples/in.sto" -var model models/nequip-sto.json \
  -var style symmetrix/nequip/foundation/float32
```

The [water input](../pair_symmetrix/examples/in.water) uses eight
molecules in a periodic cell, a 0.5 fs timestep and a 0.25 Å skin.
It is a short test starting from a regular array of molecules. Use an
equilibrated structure for liquid properties.

```bash
examples=pair_symmetrix/examples
SYMMETRIX_METAL_POLAR_PROJECTION=direct "$LMP" -log none -in "$examples/in.water" \
  -var model models/polar.json -var style 'symmetrix/mace/polar/metal charge 0 spin 1'
"$LMP" -log none -in "$examples/in.water" -var model models/polar.json \
  -var style 'symmetrix/mace/polar direct charge 0 spin 1'
```

## Settings for production inputs

- Use `units metal` for eV, Å and ps. The GPU and CPU PolarMACE direct
  styles reject other units. The pre-existing CPU styles assume the
  supplied model already uses the selected units. Choose the Apple GPU with the
  explicit `/metal` pair style. Set `atom_modify map yes` before creating
  the box and use `newton on`. Run the GPU styles on a single MPI rank.
- Set the skin with `neighbor` in LAMMPS. Start with
  `neigh_modify every 1 delay 0 check yes`. The ASE PolarMACE skin
  environment variable only affects ASE.
- Use `compute peatom all pe/atom` for site energies and
  `compute pconfig all pressure NULL pair` for pressure without kinetic
  contributions. Only global virials are available. For stress comparisons
  in a common frame, negate the pressure in bar, divide by the LAMMPS
  `metal` conversion factor (1.6021765 × 10⁶ in this revision) and reorder
  components from `xx yy zz xy xz yz` to ASE's `xx yy zz yz xz xy`.
- PolarMACE requires a fully periodic 3D cell. Use fixed cells because a
  reciprocal mode crossing the cutoff can cause an energy jump. The
  pair style evaluates its own electrostatics. Leave `kspace_style` unset.
  The inputs `charge` and `spin` specify total charge in elementary charges
  and spin multiplicity. Their defaults are 0 and 1.
- Choose `SYMMETRIX_METAL_POLAR_PROJECTION=auto` (default), `direct`,
  `fft` or `mesh` before launching LAMMPS. For large cells, see the
  [full mesh and memory controls](metal-reference.md#electrostatic-projection).
  Compare identical projections when timing LAMMPS and ASE.

## Optional ASE comparison tests

Install the [ASE extensions](apple-metal.md#build-from-source) and
[generate all test models](metal-validation.md#generate-test-models).
The generated weights are suitable for regression tests only. Use
the Python wrapper from the staged LAMMPS revision with its matching
shared library. Keep `WORK` and `mode` from the build commands above.
Run this setup once per fresh build directory.

```bash
mkdir -p "$WORK/py-$mode"
cp -R "$WORK/src/python/lammps" "$WORK/py-$mode/"
ln -s "$WORK/build-$mode/liblammps.dylib" "$WORK/py-$mode/lammps/liblammps.dylib"
export PYTHONPATH="$WORK/py-$mode"
export SYMMETRIX_TEST_LAMMPS="$mode"
export SYMMETRIX_TEST_MP_MEDIUM="$PWD/metal-fixtures/mace-medium.json"
export SYMMETRIX_TEST_FAMILIES="$PWD/metal-fixtures"
python -m pytest -q -rs pair_symmetrix/test/test_apple.py
```

After a force evaluation, `lmp.extract_pair("symmetrix_metal")` returns
1 for Metal or 0 for CPU. Other scalar diagnostics include
`symmetrix_precision_bits`, `symmetrix_calls`, `symmetrix_edges`,
`symmetrix_graph_s` and `symmetrix_reduce_s`. The timing counters are
cumulative. On one process, `symmetrix_total_charge` gives the predicted
PolarMACE charge. For the CPU PolarMACE grid, verify that
`symmetrix_lammps_grid` is 1 before reporting a mesh measurement.
