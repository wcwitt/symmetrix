#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Evaluator {
    virtual ~Evaluator() = default;
    virtual double compute(int n, const double* x, const int* numbers, const double* cell, const bool* pbc,
                           double* forces, double* virial, double* energies) = 0;
    virtual bool has_charge_spin() const { return false; }
    virtual void set_charge_spin(double charge, double spin)
    {
        if (charge != 0 or spin != 1) throw std::runtime_error("the model has no total charge and spin embedding");
    }
};

std::unique_ptr<Evaluator> mace_foundation_cpu(const std::string& file, const std::string& dtype, double skin);
std::unique_ptr<Evaluator> mace_foundation_cuda(const std::string& file, const std::string& dtype, double skin);

namespace mace_foundation {

struct NeighborList { std::vector<int> start, j, S; };
void neighbor_list(int n, const double* x, const double* cell, const bool* pbc, double cutoff, NeighborList& nl);

}  // namespace mace_foundation
