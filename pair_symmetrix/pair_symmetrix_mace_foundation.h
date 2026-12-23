/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(symmetrix/mace/foundation,PairSymmetrixMACEFoundation<double>);
PairStyle(symmetrix/mace/foundation/float32,PairSymmetrixMACEFoundation<float>);
#ifdef SYMMETRIX_METAL
PairStyle(symmetrix/mace/foundation/metal,PairSymmetrixMACEFoundationMetal);
#endif
// clang-format on
#else

#ifndef LMP_PAIR_SYMMETRIX_MACE_FOUNDATION_H
#define LMP_PAIR_SYMMETRIX_MACE_FOUNDATION_H

#include "pair.h"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

template <class Precision> class MACEFoundation;

#ifdef SYMMETRIX_METAL
namespace mace_foundation { struct MetalEngine; }
#endif

namespace LAMMPS_NS {

template <typename Precision>
class PairSymmetrixMACEFoundation : public Pair {

 public:
  PairSymmetrixMACEFoundation(class LAMMPS *);
  ~PairSymmetrixMACEFoundation() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void *extract(const char *, int &) override;
  void coeff(int, char **) override;
  double init_one(int, int) override;
  void init_style() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  template <class Sh> void compute_node_energies_forces();

  std::unique_ptr<MACEFoundation<Precision>> mace;
  std::vector<int> mace_types;
  std::map<std::string, double> profile;
  bool use_metal = false;
#ifdef SYMMETRIX_METAL
  std::unique_ptr<mace_foundation::MetalEngine> metal;
  bool gather = false;
  std::vector<std::array<double, 6>> node_virial;
#endif
  bool exchange = false;
  int nlocal = 0;
  int nall = 0;
  void allocate();

  const std::array<std::string,118> periodic_table =
    { "H", "He",
     "Li", "Be",                                                              "B",  "C",  "N",  "O",  "F", "Ne",
     "Na", "Mg",                                                             "Al", "Si",  "P",  "S", "Cl", "Ar",
     "K",  "Ca", "Sc", "Ti",  "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
     "Rb", "Sr",  "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te",  "I", "Xe",
     "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
                       "Hf", "Ta",  "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
     "Fr", "Ra", "Ac", "Th", "Pa",  "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
                       "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};
};


#ifdef SYMMETRIX_METAL
class PairSymmetrixMACEFoundationMetal : public PairSymmetrixMACEFoundation<float> {
 public:
  explicit PairSymmetrixMACEFoundationMetal(class LAMMPS *);
};
#endif

}    // namespace LAMMPS_NS

#endif
#endif
