#pragma once
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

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
