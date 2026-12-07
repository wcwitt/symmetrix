"""Python interface for Symmetrix architecture variants."""

import importlib
from importlib.metadata import PackageNotFoundError, version

from ._architectures import (
    available_architectures,
    default_architecture,
    load_native,
)
from .calculator import Symmetrix as Symmetrix


try:
    __version__ = version("symmetrix")
except PackageNotFoundError:
    __version__ = "unknown"


_NATIVE_EXPORTS = {
    "CubicSpline",
    "CubicSplineKokkos",
    "CubicSplineSet",
    "CubicSplineSetKokkos",
    "MACE",
    "MACEFloat",
    "MACEKokkos",
    "MACEKokkosFloat",
    "MACEPolar",
    "MultilayerPerceptron",
    "MultilayerPerceptronKokkos",
    "MultivariatePolynomial",
    "MultivariatePolynomialKokkos",
    "NequIP",
    "NequIPFloat",
    "NequIPKokkos",
    "NequIPKokkosFloat",
    "ZBL",
    "ZBLKokkos",
    "_binomial_coefficient",
    "_combinations",
    "_finalize_kokkos",
    "_generate_indices",
    "_init_kokkos",
    "_kokkos_is_initialized",
    "_partitions",
    "_permutations",
    "_product_repeat",
    "_sum",
    "_two_part_partitions",
    "real_sph_harm",
    "real_sph_harm_xyz",
    "sph_harm",
    "sph_harm_xyz",
    "sphericart_complex",
    "sphericart_real_sph_harm",
    "sphericart_sph_harm",
}

__all__ = [
    "Symmetrix",
    "available_architectures",
    "default_architecture",
    "load_native",
    *_NATIVE_EXPORTS,
]


def __getattr__(name):
    if name == "symmetrix":
        return importlib.import_module(".symmetrix", __name__)
    if name in _NATIVE_EXPORTS:
        return getattr(load_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
