#include "cpu_preset.hpp"

template <class Precision, int I> void compute_node_energies_forces(MACEFoundation<Precision>& mace)
{
    using Sh = std::tuple_element_t<I, Presets>;
    // E = \sum_i E_i,  \mathbf{r}_{ij} = \mathbf{x}_j - \mathbf{x}_i,  \mathbf{F}_{ij} = -\partial E / \partial \mathbf{r}_{ij},  \bar{X} = \partial E / \partial X
    mace.template compute_first_layer<Sh>();
    mace.template compute_second_layer<Sh>();
    mace.template compute_readouts<Sh>();
    mace.template reverse_second_layer<Sh>();
    mace.template reverse_first_layer<Sh>();
}

template void compute_node_energies_forces<float, SYMMETRIX_PRESET>(MACEFoundation<float>&);
template void compute_node_energies_forces<double, SYMMETRIX_PRESET>(MACEFoundation<double>&);
