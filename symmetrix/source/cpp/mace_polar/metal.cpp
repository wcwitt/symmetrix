#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "mace_polar_metal.hpp"

namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_mace_polar_metal, m) {
    py::class_<PolarMetal>(m, "MACEPolarMetal")
        .def(py::init(&make_polar_metal))
        .def_readonly("atomic_numbers", &PolarMetal::atomic_numbers)
        .def_readonly("r_cut", &PolarMetal::r_cut)
        .def_readonly("profile", &PolarMetal::profile)
        .def("compute", [](PolarMetal& self, Array<int> types, Array<int> counts, Array<int> senders,
                           Array<int> neighbors, Array<double> xyz, Array<double> r, Array<double> positions,
                           Array<double> cell, double charge, double spin) {
            long n = types.size(), e = r.size();
            if (n <= 0 || n > INT_MAX || e > INT_MAX || counts.size() != n || senders.size() != e ||
                neighbors.size() != e || xyz.size() != 3 * e || positions.size() != 3 * n || cell.size() != 9)
                throw std::invalid_argument("invalid PolarMACE graph or empty structure");
            Array<double> en(n), f({e, 3L}), pos({n, 3L}), virial(6);
            {
                py::gil_scoped_release release;
                self.compute({types.data(), size_t(n)}, {counts.data(), size_t(n)}, {senders.data(), size_t(e)},
                             {neighbors.data(), size_t(e)}, {xyz.data(), size_t(3 * e)}, {r.data(), size_t(e)},
                             {positions.data(), size_t(3 * n)}, {cell.data(), 9}, charge, spin, en.mutable_data(),
                             f.mutable_data(), pos.mutable_data(), virial.mutable_data());
            }
            return py::make_tuple(en, f, pos, virial);
        });
}
