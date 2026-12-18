#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <string>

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
