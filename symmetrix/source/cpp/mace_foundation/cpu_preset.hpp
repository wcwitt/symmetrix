#pragma once

#include "mace_foundation.hpp"

// The kernels of preset I of Presets. cpu_preset.cpp defines them for one preset
// (SYMMETRIX_PRESET), so the presets compile in parallel translation units.
template <class Precision, int I> void compute_node_energies_forces(MACEFoundation<Precision>& mace);
