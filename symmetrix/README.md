# `symmetrix`

To build the `symmetrix` Python package:

```
git clone --recursive https://github.com/wcwitt/symmetrix
cd symmetrix/symmetrix
pip install .
```

Each build produces one named native architecture. The default name is `cpu` when no CUDA compiler
is detected and `cuda` when one is detected. Override the name, for example when producing several
optimized variants, with
```
python -m pip wheel . -w wheel-cpu-avx512 \
    -Ccmake.define.CMAKE_CUDA_COMPILER=OFF \
    -Ccmake.define.SYMMETRIX_ARCHITECTURE_NAME=cpu_avx512

python -m pip wheel . -w wheel-cuda-sm80 \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 \
    -Ccmake.define.SYMMETRIX_ARCHITECTURE_NAME=cuda_sm80
```
Architecture names must be valid Python identifiers. They label variants but do not themselves
enable CUDA or select compiler options.

Independently built wheels with the same package version, Python ABI and platform tag can be merged:
```
python tools/assemble_wheel.py --output-dir dist \
    --default-architecture cpu \
    wheel-cpu/*.whl wheel-cpu-avx512/*.whl wheel-cuda-sm80/*.whl
```
Select a variant with `Symmetrix(model, architecture="cuda_sm80")`. If `architecture` is omitted,
the `SYMMETRIX_ARCHITECTURE` environment variable or the assembled wheel's default is used.
The older `device=` argument remains an alias for `architecture=`.

For a CPU architecture, `use_kokkos` switches between the non-Kokkos OpenMP implementation and
Kokkos-Serial. For a CUDA architecture it switches between the non-Kokkos CPU implementation and
Kokkos-CUDA.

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
arguments set the values used when `atoms.info` has none. The GPU evaluator needs a build that found CUDA (Kokkos is not
needed) and supports the tensor products of MACE-POLAR-1 only.
`test/test_mace_polar.py` compares both with PyTorch for the model in `$SYMMETRIX_POLAR_MODEL`.
