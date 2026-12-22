import logging

import numpy as np
import torch
from scipy.interpolate import CubicSpline


def _block(linear, i_in, i_out):
    for ins, w in zip(linear.instructions, linear.weight_views()):
        if (ins.i_in, ins.i_out) == (i_in, i_out):
            return (w * ins.path_weight).detach().cpu().numpy()
    raise RuntimeError(f"No path {i_in} -> {i_out} in {linear}.")


def _bias(linear):
    x = torch.zeros(1, linear.irreps_in.dim, dtype=torch.float64)
    with torch.no_grad():
        return linear(x)[0].numpy(force=True)


def _gate_constants(gate):
    if hasattr(gate, "_scalar_cst"):
        return gate._scalar_cst, gate._gate_cst
    return gate.act_scalars.acts[0].cst, gate.act_gates.acts[0].cst


def extract_mace_data_nonlinear(
    model, atomic_numbers, num_spline_points=256, r_min=0.5
):
    from .extract_mace_data import symmetric_contraction

    bc_type = ("not-a-knot", "clamped")
    zs = model.atomic_numbers.tolist()
    if len(atomic_numbers) == 0:
        atomic_numbers = sorted(zs)
    index = [zs.index(a) for a in atomic_numbers]
    T = len(index)
    eye = torch.eye(len(zs), dtype=torch.float64)
    layers = len(model.interactions)
    if (
        layers not in (2, 3)
        or any(
            not isinstance(i, type(model.interactions[0])) for i in model.interactions
        )
        or model.spherical_harmonics._lmax != 3
    ):
        raise RuntimeError(
            "Only two- and three-layer models of this interaction block with l_max 3 are supported."
        )
    if len(model.readouts) != (1 if layers == 3 else 2):
        raise RuntimeError(
            "Three-layer models need a single readout (use_last_readout_only), two-layer models two."
        )
    inter_0, inter_1 = model.interactions[:2]
    prod_0, prod_1 = model.products[:2]
    scale = model.scale_shift.scale.item()
    shift = model.scale_shift.shift.item()
    E = inter_1.linear_up.irreps_out.count("0e")
    E0 = inter_0.linear_up.irreps_out.count("0e")
    N = model.node_embedding.linear.irreps_out.count("0e")
    L_max = prod_0.linear.irreps_out.lmax
    output = {
        "format_version": 3,
        "num_channels": E,
        "num_channels_node": N,
        "ordered_pairs": True,
        "r_cut": model.r_max.item(),
        "l_max": model.spherical_harmonics._lmax,
        "L_max": L_max,
        "atomic_numbers": atomic_numbers,
        "num_elements": T,
    }
    if layers == 3:
        output["num_layers"] = 3
    if layers == 3 or E0 != E:
        output["num_channels_0"] = E0
    num_LM = (L_max + 1) ** 2
    readout_1 = (
        _block(model.readouts[0].linear, 0, 0) if layers == 2 else np.zeros((N, 1))
    )
    W_lin = [
        [_block(p.linear, l, l) for l in range(p.linear.irreps_out.lmax + 1)]
        for p in model.products
    ]
    W_up1 = [_block(inter_1.linear_up, l, l) for l in range(L_max + 1)]
    if layers == 3:
        inter_2 = model.interactions[2]
        W_skip1 = [_block(inter_1.skip_tp, l, l) for l in range(L_max + 1)]
        W_up2 = [_block(inter_2.linear_up, l, l) for l in range(L_max + 1)]
        W_skip2 = _block(inter_2.skip_tp, 0, 0)

    # quantities linear in the node features h0 of layer 0 (with no bias), as rows per element
    def node_constants(h0):
        with torch.no_grad():
            hup = inter_0.linear_up(h0)
            sc = inter_0.skip_tp(h0)[:, :N].numpy(force=True)
            c = {
                "H0_weights": hup.numpy(force=True),
                "residual_0": inter_0.linear_res(hup).numpy(force=True)[:, : 4 * N],
                "H1_bias": sc @ W_up1[0],
            }
            e = (scale * sc @ readout_1)[:, 0]
            if hasattr(model, "embedding_readout"):
                e = e + model.embedding_readout.linear(h0).numpy(force=True)[:, 0]
        c["atomic_energies"] = e
        if layers == 2:
            c["H2_bias"] = sc @ _block(inter_1.skip_tp, 0, 0)
        else:
            c["H2_input_bias"] = sc @ W_skip1[0] @ W_up2[0]
            c["H3_bias"] = sc @ W_skip1[0] @ W_skip2
        return c

    with torch.no_grad():
        H0 = model.node_embedding(eye)
    nc = node_constants(H0)
    Hup0, res0 = nc["H0_weights"], nc["residual_0"]

    last = model.readouts[-1]
    output["atomic_energies"] = [
        torch.atleast_1d(model.atomic_energies_fn.atomic_energies.squeeze())[i].item()
        + shift
        + float(nc["atomic_energies"][i])
        + (
            scale * float(_bias(last.linear_2)[0])
            if hasattr(last, "linear_mid")
            else 0.0
        )
        for i in index
    ]

    if hasattr(model, "joint_embedding"):
        output.update(_embedding(model, node_constants, N))

    from mace.modules.radial import ZBLBasis

    output["has_zbl"] = bool(getattr(model, "pair_repulsion", False))
    if output["has_zbl"]:
        zbl = model.pair_repulsion_fn
        if not isinstance(zbl, ZBLBasis):
            raise RuntimeError("Only ZBL pair_repulsion is supported.")
        output["zbl_a_exp"] = zbl.a_exp.item()
        output["zbl_a_prefactor"] = zbl.a_prefactor.item()
        output["zbl_c"] = (scale * zbl.c.numpy(force=True)).tolist()
        output["zbl_covalent_radii"] = zbl.covalent_radii.numpy(force=True).tolist()
        output["zbl_p"] = zbl.p.item()

    ### ----- RADIAL FUNCTIONS, DENSITIES AND FIRST-LAYER BASIS -----

    logging.info("radial functions")
    r = np.linspace(r_min, output["r_cut"], num_spline_points)
    r_t = torch.tensor(r, dtype=torch.float64).unsqueeze(-1)
    alpha = [inter.alpha.item() for inter in model.interactions]
    beta = [inter.beta.item() for inter in model.interactions]
    values = [[] for _ in range(layers)]
    derivs = [[] for _ in range(layers)]
    density_values = [[] for _ in range(layers)]
    density_derivs = [[] for _ in range(layers)]
    hidden = [[] for _ in range(layers)]
    for i in index:
        for j in index:
            bessels = model.radial_embedding(
                r_t, eye, torch.tensor([[j], [i]]), model.atomic_numbers
            )
            bessels, cutoff = bessels if isinstance(bessels, tuple) else (bessels, None)
            cutoff = torch.ones_like(r_t) if cutoff is None else cutoff
            for layer, inter in enumerate(model.interactions):
                with torch.no_grad():
                    feats = torch.cat(
                        [
                            bessels,
                            inter.source_embedding(eye)[[j]].expand(len(r), -1),
                            inter.target_embedding(eye)[[i]].expand(len(r), -1),
                        ],
                        dim=-1,
                    )
                    out = []
                    hook = list(inter.conv_tp_weights.modules())[
                        -1
                    ].register_forward_pre_hook(lambda m, x: out.append(x[0]))
                    R = (inter.conv_tp_weights(feats) * cutoff).numpy(force=True)
                    R *= 2 * np.sqrt(np.pi)
                    hook.remove()
                    D = (torch.tanh(inter.density_fn(feats) ** 2) * cutoff).numpy(
                        force=True
                    )[:, 0]
                if layer == 0 or layers == 3:
                    hidden[layer].append(
                        torch.cat([out[0] * cutoff, cutoff], dim=-1).numpy(force=True)
                    )
                if layers == 2:
                    spl = CubicSpline(r, R, bc_type=bc_type)
                    values[layer].append(R.T.tolist())
                    derivs[layer].append(spl(r, 1).T.tolist())
                spl = CubicSpline(r, D * beta[layer] / alpha[layer], bc_type=bc_type)
                density_values[layer].append(spl(r).tolist())
                density_derivs[layer].append(spl(r, 1).tolist())
    output["radial_spline_r_min"] = r_min
    for layer in range(layers):
        if layers == 2:
            output[f"radial_spline_values_{layer}"] = values[layer]
            output[f"radial_spline_derivs_{layer}"] = derivs[layer]
        output[f"A{layer}_scaled"] = True
        output[f"A{layer}_spline_r_min"] = r_min
        output[f"A{layer}_spline_values"] = density_values[layer]
        output[f"A{layer}_spline_derivs"] = density_derivs[layer]

    def last_linear(layer):
        linear = list(model.interactions[layer].conv_tp_weights.modules())[-1]
        W = linear.weight.numpy(force=True)
        b = linear.bias.numpy(force=True)
        return 2 * np.sqrt(np.pi) * np.hstack([W, b[:, None]])

    if layers == 2:
        Hk = np.concatenate(hidden[0])
        Rk = np.concatenate([np.array(v).T for v in values[0]])
        U = np.linalg.lstsq(Hk, Rk, rcond=None)[0].T
        if np.linalg.norm(Hk @ U.T - Rk) > 1e-10 * np.linalg.norm(Rk):
            raise RuntimeError("the radial MLP's last layer is not linear")
    else:
        U = last_linear(0)
    output["first_layer_weights"] = U.flatten().tolist()
    output["first_layer_values"] = [h.T.tolist() for h in hidden[0]]
    output["first_layer_derivs"] = [
        CubicSpline(r, h, bc_type=bc_type)(r, 1).T.tolist() for h in hidden[0]
    ]
    output["first_layer_basis_size"] = U.shape[1]
    if layers == 3:
        for layer in (1, 2):
            W = last_linear(layer)
            output[f"radial_hidden_weights_{layer}"] = W.flatten().tolist()
            output[f"radial_hidden_values_{layer}"] = [
                h.T.tolist() for h in hidden[layer]
            ]
            output[f"radial_hidden_derivs_{layer}"] = [
                CubicSpline(r, h, bc_type=bc_type)(r, 1).T.tolist()
                for h in hidden[layer]
            ]

    ### ----- LAYER 0 -----

    logging.info("layer 0")
    output["H0_weights"] = Hup0[index, :].flatten().tolist()
    output["A0_weights"] = [
        [
            (_block(inter_0.linear_1, l, l) / alpha[0]).flatten().tolist()
            for l in range(4)
        ]
    ] * (1 if layers == 3 else T)
    output["residual_0"] = [res0[i].tolist() for i in index]
    cst_scalar, cst_gate = _gate_constants(inter_0.equivariant_nonlin)
    output["linear_2_0"] = [
        (_block(inter_0.linear_2, l, l) * (cst_scalar if l == 0 else cst_gate))
        .flatten()
        .tolist()
        for l in range(4)
    ]

    def agnostic(module):
        return [0] * T if module.contractions[0].weights_max.shape[0] == 1 else index

    output.update(
        symmetric_contraction(
            0,
            prod_0.symmetric_contractions,
            agnostic(prod_0.symmetric_contractions),
        )
    )

    output["H1_weights"] = np.concatenate(
        [(W_lin[0][l] @ W_up1[l]).flatten() for l in range(L_max + 1)]
    ).tolist()
    output["H1_bias"] = [nc["H1_bias"][i].tolist() for i in index]

    ### ----- LAYERS AFTER THE FIRST -----

    logging.info("Phi1")
    tp = inter_1.conv_tp
    Phi1_l = [ir[1].l for ir in tp.irreps_out]
    Phi1_clebsch_gordan, Phi1_lme, Phi1_lelm1lm2 = [], [], []

    def compute_lem(le, l, m):
        return sum(2 * Phi1_l[j] + 1 for j in range(le)) + l + m

    def compute_lme(le, l, m):
        e = le - int(sum(np.array(Phi1_l) < l))
        num_e = [int(sum(np.array(Phi1_l) == ll)) for ll in range(l + 1)]
        return sum((2 * ll + 1) * num_e[ll] for ll in range(l)) + (l + m) * num_e[l] + e

    for l1 in range(4):
        for m1 in range(-l1, l1 + 1):
            lm1 = l1 * l1 + l1 + m1
            for l2 in range(L_max + 1):
                for m2 in range(-l2, l2 + 1):
                    lm2 = l2 * l2 + l2 + m2
                    Y = torch.zeros([1, 16], dtype=torch.double)
                    Y[0, lm1] = 1.0
                    H = torch.zeros([1, num_LM * E], dtype=torch.double)
                    H[0, sum(2 * p + 1 for p in range(l2)) * E + l2 + m2] = 1.0
                    Phi = tp(
                        H,
                        Y,
                        torch.ones([1, len(tp.instructions) * E], dtype=torch.double),
                    )
                    for inter in model.interactions[2:]:
                        w = torch.ones(
                            [1, len(tp.instructions) * E], dtype=torch.double
                        )
                        if not torch.equal(inter.conv_tp(H, Y, w), Phi):
                            raise RuntimeError(
                                "the tensor products of layers 1 and 2 must be equal"
                            )
                    Phi_0 = []
                    for le in range(len(tp.instructions)):
                        start = sum(2 * Phi1_l[p] + 1 for p in range(le)) * E
                        Phi_0 += [
                            Phi[0, start + p].item() for p in range(2 * Phi1_l[le] + 1)
                        ]
                    for le in range(len(tp.instructions)):
                        l = Phi1_l[le]
                        for m in range(-l, l + 1):
                            lem = compute_lem(le, l, m)
                            if np.abs(Phi_0[lem]) > 1e-12:
                                Phi1_lme.append(compute_lme(le, l, m))
                                Phi1_clebsch_gordan.append(Phi_0[lem])
                                Phi1_lelm1lm2.append((le, lm1, lm2))
    output["Phi1_l"] = Phi1_l
    output["Phi1_clebsch_gordan"] = Phi1_clebsch_gordan
    terms = list(zip(Phi1_lme, Phi1_lelm1lm2))
    Phi1_spec = sorted(set((lme, le, lm2) for lme, (le, _, lm2) in terms))
    output["Phi1_spec"] = Phi1_spec
    output["Phi1_cg_spec"] = [
        [Phi1_spec.index((lme, le, lm2)), lm1] for lme, (le, lm1, lm2) in terms
    ]

    for layer in range(1, layers):
        logging.info(f"layer {layer}")
        inter = model.interactions[layer]
        output[f"A{layer}_weights"] = [
            (
                np.vstack(
                    [
                        _block(inter.linear_1, le, l)
                        for le in range(len(Phi1_l))
                        if Phi1_l[le] == l
                    ]
                )
                / alpha[layer]
            )
            .flatten()
            .tolist()
            for l in range(4)
        ]
        output[f"residual_{layer}_weights"] = np.concatenate(
            [_block(inter.linear_res, l, l).flatten() for l in range(L_max + 1)]
        ).tolist()
        cst_scalar, cst_gate = _gate_constants(inter.equivariant_nonlin)
        output[f"linear_2_{layer}"] = [
            (_block(inter.linear_2, l, l) * (cst_scalar if l == 0 else cst_gate))
            .flatten()
            .tolist()
            for l in range(4)
        ]
        prod = model.products[layer]
        output.update(
            symmetric_contraction(
                layer,
                prod.symmetric_contractions,
                agnostic(prod.symmetric_contractions),
            )
        )

    ### ----- LAYER INPUTS AND READOUTS -----

    if layers == 2:
        W_skip1 = _block(inter_1.skip_tp, 0, 0)
        output["H2_weights_for_M0"] = [(W_lin[0][0] @ W_skip1).flatten().tolist()] * T
        output["H2_bias"] = [nc["H2_bias"][i].tolist() for i in index]
        output["H2_weights_for_M1"] = W_lin[1][0].flatten().tolist()
    else:
        output["H2_input_weights_for_M1"] = np.concatenate(
            [(W_lin[1][l] @ W_up2[l]).flatten() for l in range(L_max + 1)]
        ).tolist()
        output["H2_input_weights_for_M0"] = np.concatenate(
            [(W_lin[0][l] @ W_skip1[l] @ W_up2[l]).flatten() for l in range(L_max + 1)]
        ).tolist()
        output["H2_input_bias"] = [nc["H2_input_bias"][i].tolist() for i in index]
        output["H3_weights_for_M0"] = [
            (W_lin[0][0] @ W_skip1[0] @ W_skip2).flatten().tolist()
        ]
        output["H3_weights_for_M1"] = (W_lin[1][0] @ W_skip2).flatten().tolist()
        output["H3_weights_for_M2"] = W_lin[2][0].flatten().tolist()
        output["H3_bias"] = [nc["H3_bias"][i].tolist() for i in index]
    output["readout_1_weights_for_M0"] = (
        scale * (W_lin[0][0] @ readout_1)[:, 0]
    ).tolist()
    output["readout_2_weights_1"] = _block(last.linear_1, 0, 0).T.flatten().tolist()
    if hasattr(last, "linear_mid"):
        output["readout_2_weights_mid"] = (
            _block(last.linear_mid, 0, 0).T.flatten().tolist()
        )
        output["readout_2_bias_mid"] = _bias(last.linear_mid).tolist()
    output["readout_2_weights_2"] = (
        scale * _block(last.linear_2, 0, 0).T.flatten()
    ).tolist()
    act = last.non_linearity.acts[0]
    if act.f is not torch.nn.functional.silu:
        raise RuntimeError("Only SiLU readout activations are supported.")
    output["readout_2_scale_factor"] = act.cst
    return output


def _embedding(model, node_constants, N):
    """Total charge and spin: the node features of layer 0 are h0 + g with
    g = SiLU(P [e_1(x_1); e_2(x_2); ...]), e_k the embedding tables. Every
    per-element constant c that is linear in h0 gains D_c g; D_c is stored."""
    embedding = model.joint_embedding
    project = list(embedding.project)
    if (
        len(project) != 2
        or not isinstance(project[1], torch.nn.SiLU)
        or project[0].bias is not None
    ):
        raise RuntimeError(
            "Only joint embeddings projected by Linear (no bias) + SiLU are supported."
        )
    features = []
    for name, spec in embedding.specs.items():
        if spec["type"] != "categorical" or spec["per"] != "graph":
            raise RuntimeError(
                f"The embedding of {name} must be categorical and per graph."
            )
        if name not in ("total_charge", "total_spin"):
            raise RuntimeError(
                f"Only total_charge and total_spin embeddings are supported, not {name}."
            )
        features.append(
            {
                "name": name,
                "offset": int(spec.get("offset", 0)),
                "weights": embedding.embedders[name].weight.numpy(force=True).tolist(),
            }
        )
    with torch.no_grad():
        maps = node_constants(torch.eye(N, dtype=torch.float64))
    return {
        "embedding": {
            "features": features,
            "projection": project[0].weight.numpy(force=True).tolist(),
        },
        "embedding_maps": {
            k: (np.atleast_2d(v.T) if v.ndim == 2 else v[None, :]).tolist()
            for k, v in maps.items()
        },
    }
