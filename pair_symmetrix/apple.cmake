# Include from LAMMPS after adding libsymmetrix.
set(_symmetrix_root "${CMAKE_CURRENT_LIST_DIR}/../libsymmetrix")
include("${_symmetrix_root}/Apple.cmake")
if(APPLE)
  set_property(SOURCE "${LAMMPS_SOURCE_DIR}/pair_symmetrix_mace_foundation.cpp"
               APPEND PROPERTY COMPILE_OPTIONS -fbracket-depth=512)
endif()
if(SYMMETRIX_ACCELERATE)
  symmetrix_accelerate_target(lammps)
endif()
if(SYMMETRIX_METAL)
  target_compile_definitions(lammps PRIVATE SYMMETRIX_METAL)
  # Compile exactly the engines used by the ASE extensions, without Python.
  target_sources(lammps PRIVATE
    "${_symmetrix_root}/source/mace_foundation_metal.mm"
    "${_symmetrix_root}/source/nequip_foundation_metal.mm"
    "${_symmetrix_root}/source/mace_polar_metal.mm")
  target_include_directories(lammps PRIVATE
    "${_symmetrix_root}/external/sphericart/sphericart/include"
    "${CMAKE_CURRENT_LIST_DIR}")
  target_compile_options(lammps PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fbracket-depth=512>)
  symmetrix_metal_target(lammps)
  target_link_libraries(lammps PRIVATE sphericart)
endif()
