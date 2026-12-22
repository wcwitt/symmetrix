#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

template<class Precision> class MACEFoundation;

namespace mace_foundation {

// The host fills shared spline locations using the original double precision distances.
// The returned edge-force storage remains valid up to the next call.
struct MetalLocation {
    int knot;
    float t;
};
struct MetalEntry {
    int edge, receiver;
};
struct MetalEngine {
    const MACEFoundation<float>* reference = nullptr;
    // The sender adjacency stays valid until the next run. Reuse it to
    // reduce both directions of the edge forces without atomic updates.
    const int* sender_start = nullptr;
    const MetalEntry* sender_edges = nullptr;
    virtual ~MetalEngine() = default;
    virtual MetalLocation* locations(size_t edges) = 0;
    virtual const float* run(MACEFoundation<float>& model, std::map<std::string, double>& profile) = 0;
};

std::unique_ptr<MetalEngine> make_metal(MACEFoundation<float>& model, std::map<std::string, double>& profile);

} // namespace mace_foundation

template<class T> class NequIPFoundation;
struct NequIPMetal {
    virtual ~NequIPMetal() = default;
    virtual void run(NequIPFoundation<float>&, std::map<std::string, double>&) = 0;
};
std::unique_ptr<NequIPMetal> make_nequip_metal(NequIPFoundation<float>&, std::map<std::string, double>&);

struct PolarMetal {
    std::map<std::string, double> profile;
    std::vector<int> atomic_numbers;
    double r_cut;
    virtual ~PolarMetal() = default;
    virtual void compute(std::span<const int> types, std::span<const int> counts, std::span<const int> senders,
                         std::span<const int> neighbors, std::span<const double> xyz, std::span<const double> r,
                         std::span<const double> positions, std::span<const double> cell, double charge, double spin,
                         double* energies, double* edge_force, double* position_force, double* virial) = 0;
};
std::unique_ptr<PolarMetal> make_polar_metal(const std::string& path);
