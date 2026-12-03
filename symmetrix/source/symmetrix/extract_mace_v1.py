"""Extract symmetrix model data from a MACE v1 model, the reforged MACE of the
mace_core and mace_torch packages.

Each weight matrix is read off by applying the v1 op to unit inputs, which
holds whatever layout the op stores its weights in.
"""

from collections import namedtuple

import numpy as np
import torch
from mace_core.clebsch_gordan.irreps import Irreps
from scipy.interpolate import CubicSpline

from .extract_mace_data import phi1_spec, symmetric_contraction

_Irrep = namedtuple("_Irrep", ["l", "p"])


@torch.no_grad()
def extract_mace_v1_data(backbone, species, num_spline_points=1024, r_min=0.5):
    """Extract data from a MACE v1 backbone into a structure that can be
    written as symmetrix JSON data file. The readouts and atomic energies are
    not extracted yet.

    Parameters
    ----------
    backbone: mace_torch.nn.backbone.MACEBackbone
        built at float64
    species: list(int)
        atomic numbers to extract
    num_spline_points: int, default 1024
        number of spline points to approximate the radial functions
    r_min: float, default 0.5
        minimum distance covered by the splines

    Returns
    -------
    output_data: dict with symmetrix model data
    """
    config = backbone.config
    kinds = [config.interaction_of(i) for i in range(config.num_interactions)]
    if kinds != ["plain", "residual"]:
        raise RuntimeError(
            "Currently, symmetrix only supports MACE v1 models with a plain first "
            f"and a residual second interaction, not {kinds}."
        )
    if backbone.precision != "float64":
        raise RuntimeError(
            f"Extract from a model built at float64, not {backbone.precision}."
        )

    C = config.num_channels
    l_max, L_max = config.max_ell, config.max_L
    sh, hidden = list(range(l_max + 1)), list(range(L_max + 1))
    layer_0, layer_1 = backbone.interactions
    product_0, product_1 = backbone.products
    paths_0 = [p.irrep.degree for p in layer_0.body.convolution.kernel_spec.paths]
    paths_1 = [p.irrep.degree for p in layer_1.body.convolution.kernel_spec.paths]

    atomic_numbers = sorted(int(z) for z in species)
    nodes = backbone.element_embedding(torch.tensor(atomic_numbers))
    table = backbone.element_embedding.atomic_numbers.tolist()
    elements = (
        [0] * len(atomic_numbers)
        if config.use_agnostic_product
        else [table.index(z) for z in atomic_numbers]
    )

    output = {
        "format_version": 3,
        "num_channels": C,
        "r_cut": config.r_max,
        "l_max": l_max,
        "L_max": L_max,
        "atomic_numbers": atomic_numbers,
        "num_elements": len(atomic_numbers),
    }

    ### ----- RADIAL SPLINES -----

    r = np.linspace(r_min, config.r_max, num_spline_points)
    lengths = torch.tensor(r).unsqueeze(-1)
    edge_index = torch.tensor([[0], [1]]).repeat(1, len(r))
    for layer in (0, 1):
        output[f"radial_spline_values_{layer}"] = []
        output[f"radial_spline_derivs_{layer}"] = []
    for i, a in enumerate(atomic_numbers):
        for b in atomic_numbers[i:]:
            radial, envelope = backbone.radial_embedding(
                lengths, torch.tensor([a, b]), edge_index
            )
            for layer, interaction in enumerate(backbone.interactions):
                R = interaction.body.radial_mlp(radial)
                if interaction.body.envelope_outside:
                    R = R * envelope
                spl = CubicSpline(
                    r,
                    2 * np.sqrt(np.pi) * R.numpy(),
                    axis=0,
                    bc_type=("not-a-knot", "clamped"),
                )
                output[f"radial_spline_values_{layer}"].append(spl(r).T.tolist())
                output[f"radial_spline_derivs_{layer}"].append(spl(r, 1).T.tolist())
    output["radial_spline_r_min"] = float(r[0])

    ### ----- H0 -----

    output["H0_weights"] = layer_0.body.linear_up(nodes.features).flatten().tolist()

    ### ----- A0 -----

    def message_0(x, one_hot):
        x = layer_0.body.linear(x) / layer_0.body.neighbours
        return layer_0.skip(x, one_hot.expand(len(x), -1))

    output["A0_scaled"] = False
    output["A0_weights"] = [
        [
            _matrix(lambda x: message_0(x, one_hot), paths_0, l, sh, l, C)
            .flatten()
            .tolist()
            for l in sh
        ]
        for one_hot in nodes.one_hot
    ]

    ### ----- M0 -----

    output.update(
        symmetric_contraction(0, _Contraction(product_0.contraction), elements)
    )

    ### ----- H1 -----

    output["H1_weights"] = (
        np.stack(
            [
                _matrix(
                    lambda x: layer_1.body.linear_up(product_0.linear(x)),
                    hidden,
                    l,
                    hidden,
                    l,
                    C,
                )
                for l in hidden
            ]
        )
        .flatten()
        .tolist()
    )

    ### ----- Phi1 -----

    output.update(phi1_spec(_Convolution(layer_1.body), C, l_max, L_max))

    ### ----- A1 -----

    output["A1_scaled"] = False
    output["A1_weights"] = [
        np.stack(
            [
                _matrix(
                    lambda x: layer_1.body.linear(x) / layer_1.body.neighbours,
                    paths_1,
                    p,
                    sh,
                    l,
                    C,
                )
                for p, degree in enumerate(paths_1)
                if degree == l
            ]
        )
        .flatten()
        .tolist()
        for l in sh
    ]

    ### ----- M1 -----

    output.update(
        symmetric_contraction(1, _Contraction(product_1.contraction), elements)
    )

    ### ----- H2 -----

    output["H2_weights_for_M0"] = [
        _matrix(
            lambda x: layer_1.skip(product_0.linear(x), one_hot.expand(len(x), -1)),
            hidden,
            0,
            [0],
            0,
            C,
        )
        .flatten()
        .tolist()
        for one_hot in nodes.one_hot
    ]
    output["H2_weights_for_M1"] = (
        _matrix(product_1.linear, [0], 0, [0], 0, C).flatten().tolist()
    )

    return output


def _matrix(f, degrees_in, term_in, degrees_out, term_out, C):
    """The [C, C] matrix, input channel by output channel, that the equivariant
    map f applies from one term of its input to one term of its output, read at
    the m = 0 component. Features hold C channels of each term, grouped by term
    and channel-major (mul_ir)."""
    l = degrees_in[term_in]
    assert degrees_out[term_out] == l
    start_in = C * sum(2 * d + 1 for d in degrees_in[:term_in])
    start_out = C * sum(2 * d + 1 for d in degrees_out[:term_out])
    k = torch.arange(C)
    x = torch.zeros(C, C * sum(2 * d + 1 for d in degrees_in), dtype=torch.float64)
    x[k, start_in + k * (2 * l + 1) + l] = 1.0
    return f(x)[:, start_out + k * (2 * l + 1) + l].numpy()


class _Contraction:
    """A v1 symmetric contraction, as symmetric_contraction() reads one."""

    def __init__(self, op):
        spec = op.kernel_spec
        self.irreps_in = [
            (1, _Irrep(ir.degree, ir.parity)) for _, ir in Irreps.parse(spec.irreps_in)
        ]
        self.irreps_out = [
            (1, _Irrep(ir.degree, ir.parity)) for _, ir in Irreps.parse(spec.irreps_out)
        ]
        n = spec.correlation
        dim_in = sum(2 * ir.l + 1 for _, ir in self.irreps_in)
        weights = list(op.weights)
        self.contractions = [
            _Target(list(tables), weights[o * n : (o + 1) * n], dim_in)
            for o, tables in enumerate(op.bases)
        ]


class _Target:
    """One output irrep of a v1 contraction: its basis and weights by body order."""

    def __init__(self, tables, weights, dim_in):
        self.correlation = len(tables)
        self.weights_max = weights[-1]
        self.weights = weights[-2::-1]
        self._tables = tables
        self._dim_in = dim_in

    def U_tensors(self, order):
        table = self._tables[order - 1]  # [paths, 2L+1, dim_in**order]
        U = table.reshape(*table.shape[:2], *[self._dim_in] * order)
        return U.movedim(0, -1)


class _Convolution:
    """A v1 convolution, as phi1_spec() probes one: one edge onto one node."""

    def __init__(self, body):
        self.irreps_out = [
            (1, _Irrep(p.irrep.degree, p.irrep.parity))
            for p in body.convolution.kernel_spec.paths
        ]
        self.instructions = self.irreps_out
        self._body = body

    def to(self, device):
        return self

    def __call__(self, node_features, attributes, weights):
        edge = torch.zeros(1, dtype=torch.int64)
        weights = weights.reshape(1, self._body.num_paths, self._body.num_features)
        return self._body.convolution(node_features, attributes, weights, edge, edge, 1)
