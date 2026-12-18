# `symmetrix`

To build the `symmetrix` Python package:

```
git clone --recursive https://github.com/wcwitt/symmetrix
cd symmetrix/symmetrix
pip install .
```

If CUDA or a GPU is not detected, the defaults will build a CPU-only version, and the `use_kokkos`
flag to the ASE calculator will switch between the non-Kokkos implementation, which runs
on `OMP_NUM_THREADS` OpenMP threads, and Kokkos-Serial. Both accept `dtype="float32"`.

If CUDA and a GPU are available at build time, the defaults should produce a Kokkos-CUDA GPU version
of the package. The `use_kokkos` flag to the ASE calculator
will then switch between non-Kokkos CPU and Kokkos-CUDA GPU implementations.

For other build types, `CMake` settings need to be specified explicitly, and
they can be passed as arguments to the `pip install` command, e.g.
```
pip install --verbose . \
    --config-settings=cmake.define.CMAKE_BUILD_TYPE=Release \
    --config-settings=cmake.define.CMAKE_CXX_FLAGS="-march=native -ffast-math" \
    --config-settings=cmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    --config-settings=cmake.define.Kokkos_ENABLE_SERIAL=ON  \
    --config-settings=cmake.define.Kokkos_ENABLE_CUDA=ON  \
    --config-settings=cmake.define.Kokkos_ARCH_NATIVE=ON  \
    --config-settings=cmake.define.Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON  \
    --config-settings=cmake.define.SYMMETRIX_KOKKOS=ON  \
    --config-settings=cmake.define.SYMMETRIX_SPHERICART_CUDA=ON
```

### Generating Symmetrix `.json` model files

Generate JSON model files with the same Symmetrix version used to run simulations.
Regenerate them after updating Symmetrix.

Install the Python package with the optional MACE dependencies:

```
pip install ".[mace]"
```

Then use:

```
symmetrix_extract_mace --model my-mace.model --atomic-numbers 1 8
```
from the command line to extract a `.json` file from a Torch-based model.
The result will be `my-mace-1-8.json`, and this model is only suitable
for simulations involving H and O.

For NequIP models, install the optional NequIP dependencies (`pip install ".[nequip]"`) in a separate
environment, since `mace-torch` and `nequip` need different versions of `e3nn`, and use
```
symmetrix_extract_nequip --model nequip.net:mir-group/NequIP-OAM-S:0.1 --chemical-symbols H O
```
The model can also be a NequIP package (`.nequip.zip`) or checkpoint (`.ckpt`).
The result is `NequIP-OAM-S-0.1-H-O.json`.

### ASE Calculator

One can import the ASE calculator with
```
from symmetrix import Symmetrix
```
The calculator defaults to `use_kokkos=False`, using the non-Kokkos CPU implementation.
Pass `use_kokkos=True` to select the Kokkos implementation when built with Kokkos support.

See [the source code](source/symmetrix/calculator.py) and [this test](test/test_symmetrix_calc.py)
for additional details.

### Foundation-model calculators (experimental)

For the models of `pair_style symmetrix/mace/foundation` (see [pair_symmetrix](../pair_symmetrix/README.md)),
```
from symmetrix.experimental import MACEFoundation
# dtype "float64", "float32" or "float32-mixed"; device "cuda" or "cpu"
atoms.calc = MACEFoundation("model.json", device="cuda", dtype="float64")
```
evaluates them with the arithmetic of that pair style and a neighbor list of its own (built again when an atom has moved
by half of `skin`, 1 A by default), on CPUs with OpenMP threads, or on the GPU when CUDA was found at install time.
The GPU code is built for the GPUs of the installing machine (for all major architectures, slowly, if it has none);
elsewhere pass the architecture, e.g. `pip install ... -C cmake.define.CMAKE_CUDA_ARCHITECTURES=80`.

On Apple Silicon, build with `-C cmake.define.SYMMETRIX_METAL=ON` for Metal and
`-C cmake.define.SYMMETRIX_ACCELERATE=ON` for CPU BLAS. For example, with an exported v3 model,

```python
atoms.calc = MACEFoundation("model.json", device="metal", dtype="float32", skin=0.5)
```

For `MACEFoundation`, Metal supports the 96/0, 128/0, 128/1, 128/2, 224/2 and 256/1 presets
(channels / hidden L) with unordered pairs, and the gated 128/1 preset with 512 node
channels and ordered pairs. The padded first-layer basis width must be 32, 64 or 96.
Density scaling and ZBL repulsion are supported. Unsupported configurations and
unavailable devices raise errors.

On Metal, the default `SYMMETRIX_METAL_CONVOLUTION=auto` uses a factored
second-layer reverse convolution for hidden L=1. The two kernel groups cover
even and odd edge harmonics. Within a path, the radial derivative and the
sender gradient share a projection of the receiver adjoint. Use `classic`
to restore the previous path groups or `factored` to test the shared
projection on other presets. An explicit `SYMMETRIX_METAL_PARTS` selects
the older split receiver/sender kernels and overrides this option.

With OpenMP and at least 512 atoms, Metal runs can reuse the sender graph
for a parallel FP64 force and virial reduction. Set
`SYMMETRIX_METAL_GATHER=0` for the serial reduction. Set these options
before constructing the calculator. Its profile includes `reverse_groups`,
`factored_convolution` and the number of parallel reductions (`gather_calls`,
absent until first use). Both changes can alter floating-point summation order.

`NequIPFoundation` does the same for the models of `pair_style symmetrix/nequip/foundation`:
```
from symmetrix.experimental import NequIPFoundation
atoms.calc = NequIPFoundation("NequIP-OAM-L-0.1-H-O.json", device="cuda", dtype="float64")
```
`MACEPolar` evaluates the PolarMACE models of `pair_style symmetrix/mace/polar` and `symmetrix/mace/polar/cuda`:
```
from symmetrix.experimental import MACEPolar
atoms.calc = MACEPolar("polar-m-H-O.json", device="cuda")   # dtype "float32" or "float32-mixed"; or device="cpu" (float64)
atoms.info.update(charge=-1, spin=1)                       # total charge and spin multiplicity (defaults 0 and 1)
```
with the arithmetic of the CPU and GPU pair styles respectively and the electrostatics of their `direct` option: k-space
sums over the model's k-vectors, which is what PyTorch computes. The cell must be periodic in all three directions
(box molecules), and the cost of the sums grows with the number of atoms times the cell volume. `charge` and `spin`
arguments set the values used when `atoms.info` has none. The CUDA evaluator needs a build that found CUDA (Kokkos is not
needed) and supports the tensor products of MACE-POLAR-1 only.
`test/test_mace_polar.py` compares both with PyTorch for the model in `$SYMMETRIX_POLAR_MODEL`.

### NequIP and PolarMACE on Apple Silicon

The same `SYMMETRIX_METAL=ON` build includes dedicated ASE evaluators for both families.
Use the Symmetrix v3 JSON exported for the corresponding family and elements.

```python
from symmetrix.experimental import MACEPolar, NequIPFoundation

nequip = NequIPFoundation("nequip.json", device="metal", dtype="float32", skin=0.5)
polar = MACEPolar("polar.json", device="metal", dtype="float32", charge=0, spin=1)
```

Assign one calculator to `atoms.calc`. Both provide energy, atomic energies, forces
and fully periodic stress. Inspect `atoms.calc.evaluator.profile` after evaluation
for command submissions, elapsed GPU time and allocation samples. Both require
an Apple GPU with unified memory and Metal Performance Shaders. A Metal request
fails explicitly if the build, precision or device is unsupported.

* NequIP uses the existing foundation loader's restrictions, including degrees
  up to four, one parity per degree and matrix dimensions divisible by 16.
  It supports ZBL, partial periodicity and neighbour skin reuse. After the
  constant-input first layer, the Metal compiler specialises the forward
  tensor products for groups of paths sharing the same input representation.
  Layers with identical layouts share pipelines. The profile reports the
  total `forward_groups` and the number of unique `forward_pipelines`.
  For stricter atomic-energy accuracy on NequIP-OAM M, L and XL use
  `SYMMETRIX_NEQUIP_PRECISE=1` before construction on CPU FP32 or Metal.
* PolarMACE uses the existing two-update architecture with scalar and vector
  features. Reciprocal-space electrostatics require three-dimensional periodicity.
  The neighbour list is rebuilt on each call by default. The forward network carries FP32
  rounding residuals to limit cancellation in charge and field calculations.
  Charge and spin are inputs. External fields and dipole outputs are unsupported.

#### PolarMACE projection on Metal

By default the calculator selects a direct sum or an FFT for the forward projection of
the reciprocal fields onto the atoms. The FFT uses a 64³ or 128³ grid and
order-16 B-spline interpolation. The structure factors, reverse pass and
virial still use direct sums. Both projection methods run on Metal.

Automatic selection requires at least four grid samples per shortest period
on each axis and an atom count times wavevector count of at least eight
times the grid volume in points. Small workloads, cells outside the
resolution range and grids exceeding device limits use direct sums.
The profile reports `fft_grid` (0 for direct), `fft_order` and cumulative
`fft_calls` or `direct_calls` for the methods used.

To compare methods, set `SYMMETRIX_METAL_POLAR_PROJECTION` before constructing
the calculator. The default is `auto`. Use `direct` for a reference calculation.
Use `fft` to bypass the workload threshold. A forced FFT raises an error
when the available grids cannot resolve the cell or exceed device limits.

For a full particle-mesh calculation use `mesh`. This evaluates the structure
factors, projection and their adjoints with the same periodic B-spline
assignment. It differentiates the interpolant for the forces and uses its
structure factors for the reciprocal virial. The mesh uses 32³, 64³ or
128³ grid points with order 8, 12, 14 or 16 depending on the highest mode.
Cells beyond that range raise an error. The dense transforms and the mesh
have different performance crossovers. Test the following optional settings
on your system before a long run.

```bash
export SYMMETRIX_METAL_POLAR_MPS=1
export SYMMETRIX_METAL_POLAR_TILED=1
export SYMMETRIX_METAL_POLAR_GROUPED=1
export SYMMETRIX_METAL_POLAR_SKIN=0.25
export SYMMETRIX_METAL_POLAR_PROJECTION=mesh
```

MPS uses three matrix products for wide dense layers, separating the leading
bits and residuals. The tiled kernel shares weights across four atoms for
eligible products outside MPS. Grouping specialises the second-layer forward
tensor product in pairs of paths while preserving the original summation
order. A positive skin in Å caches the candidate
list until the cell or atom count changes or any atom moves half the skin.
The evaluator filters by the true cutoff every step. The reciprocal basis
is also reused at fixed cell. These optimisations preserve the ASE interface.

Use fixed periodic cells for MACE-POLAR-1. A reciprocal mode entering or
leaving the model cutoff under strain can cause an energy jump even in the
original FP64 implementation. Compare new exports with CPU FP64 and check
energy drift for the intended system, timestep and projection mode.

#### PolarMACE memory on Metal

The default workspace keeps the compensated forward arithmetic and FP32
gradients. It saves only the polynomial inputs needed by the product rule,
shares buffers between non-overlapping operations and packs spherical
harmonics in blocks of at most 32,768 edges. The ASE interface is unchanged.

For cumulative ablations, set `SYMMETRIX_METAL_POLAR_MEMORY` before creating
each calculator. Use a fresh process per measurement, since Metal allocations
are device-wide within the process and each calculator retains its buffers.

| Mode | Additional change |
|---|---|
| `classic` | Original full forward and gradient storage |
| `compact` | Per-channel generated polynomial kernels and compact saved operands |
| `pool` | Share compensated forward temporaries after their last read |
| `live` | Allocate gradients only during their use on the reverse pass |
| `prune` | Omit rounded values unused by adjoints and share MPS scratch |
| `stream` (default) | Bound host memory for FP64 angular values and derivatives |

Read `calc.evaluator.profile` after a calculation. `peak_metal_bytes` is the
largest Metal allocation total observed at command-buffer completion.
`workspace_bytes` covers just the shared tensor pool. `angular_scratch_bytes`
is the retained host storage for spherical harmonics and their derivatives.
Check process memory and system swap separately on unified memory. Avoid
running `classic` at large sizes without estimating how much memory it needs.

### Profiling the Metal reverse pass

All three calculators use sender-ordered kernels to accumulate the feature
gradient and the force from the same radial and angular data. The normal
execution path uses a single command buffer. To time individual stages, set
`SYMMETRIX_METAL_PROFILE=1` before constructing the calculator. This inserts
additional GPU synchronization, so unset it for throughput measurements.

Read cumulative seconds from `atoms.calc.evaluator.profile`. The counter
`gpu_reverse_convolution_s` covers the fused convolution. For NequIP this
includes every layer after the first. PolarMACE tracks charge-update field
derivatives separately in `gpu_reverse_field_s`. MACEFoundation reports the
preceding contraction and projection in `gpu_reverse_projection_s`. Its
`gpu_forward_convolution_s` and `gpu_second_s` counters separate the forward
convolution from the rest of the second layer. To reproduce
the original split MACEFoundation kernel timings, explicitly set
`SYMMETRIX_METAL_PARTS` to a receiver partition count from 1 to 16.
