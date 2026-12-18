# Metal model support and tuning

[Installation and first calculation](apple-metal.md) · [Verification](metal-validation.md)

The Apple GPU path requires a build with `SYMMETRIX_METAL=ON`, unified
memory and Metal Performance Shaders. Select the backend explicitly.
Unsupported devices, model layouts and precisions raise errors.

```python
from symmetrix.experimental import MACEFoundation, MACEPolar, NequIPFoundation

# Choose the line for your JSON export.
mace = MACEFoundation("mace.json", device="metal", dtype="float32", skin=0.5)
nequip = NequIPFoundation("nequip.json", device="metal", dtype="float32", skin=0.5)
polar = MACEPolar("polar.json", device="metal", dtype="float32", charge=0, spin=1)
```

Assign the chosen calculator to `atoms.calc`. All three return energy,
atomic energies and forces. Use a fully periodic cell for stress. For a
reference calculation use `device="cpu", dtype="float64"`. Set environment
variables **before constructing** the calculator. Use finite, non-negative
neighbour skins in Å. MACE and NequIP accept `skin` in the constructor.
PolarMACE has a separate environment setting below.

## MACEFoundation

Metal supports the 96/0, 128/0, 128/1, 128/2, 224/2 and 256/1 presets
(channels / hidden L) with unordered pairs, and the gated 128/1 preset with 512 node
channels and ordered pairs. The padded first-layer basis width must be 32, 64 or 96.
Density scaling and ZBL repulsion are supported.

On Metal, the default `SYMMETRIX_METAL_CONVOLUTION=auto` uses a factored
second-layer reverse convolution for hidden L=1. The two kernel groups cover
even and odd edge harmonics. Within a path, the radial derivative and the
sender gradient share a projection of the receiver adjoint. Use `classic`
to restore the previous path groups or `factored` to test the shared
projection on other presets. An explicit `SYMMETRIX_METAL_PARTS` selects
the older split receiver/sender kernels and overrides this option.

With OpenMP and at least 512 atoms, Metal runs can reuse the sender graph
for a parallel FP64 force and virial reduction. Set
`SYMMETRIX_METAL_GATHER=0` for the serial reduction. The profile includes `reverse_groups`,
`factored_convolution` and the number of parallel reductions (`gather_calls`,
absent until first use). Both changes can alter floating-point summation order.

## NequIPFoundation

NequIP uses the existing foundation loader's restrictions, including degrees
up to four, one parity per degree and matrix dimensions divisible by 16.
It supports ZBL, partial periodicity and neighbour skin reuse. After the
constant-input first layer, the Metal compiler specialises the forward
tensor products for groups of paths sharing the same input representation.
Layers with identical layouts share pipelines. The profile reports the
total `forward_groups` and the number of unique `forward_pipelines`.
For stricter atomic-energy accuracy on NequIP-OAM M, L and XL use
`SYMMETRIX_NEQUIP_PRECISE=1` before construction on CPU FP32 or Metal.

## MACEPolar

PolarMACE uses the existing two-update architecture with scalar and vector
features. Reciprocal-space electrostatics require three-dimensional periodicity.
The neighbour list is rebuilt on each call by default. The forward network carries FP32
rounding residuals to limit cancellation in charge and field calculations.
Charge and spin are inputs. External fields and dipole outputs are unsupported.

Use the total charge in units of the elementary charge and the spin
multiplicity. Values from `atoms.info["charge"]` and `atoms.info["spin"]`
override the calculator defaults. For example, set
`atoms.info.update(charge=0, spin=1)` for a neutral singlet.

### Electrostatic projection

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

### Memory usage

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

## Profiling the Metal reverse pass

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
