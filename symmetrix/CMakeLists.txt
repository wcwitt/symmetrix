cmake_minimum_required(VERSION 3.16)
project(Symmetrix)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "Disable IPO.")

option(SYMMETRIX_METAL "Build the native Apple Metal ASE evaluators" OFF)
option(SYMMETRIX_ACCELERATE "Use Apple Accelerate for MACEFoundation CPU products" OFF)
if((SYMMETRIX_METAL OR SYMMETRIX_ACCELERATE) AND NOT APPLE)
  message(FATAL_ERROR "SYMMETRIX_METAL and SYMMETRIX_ACCELERATE require an Apple target")
endif()

set(SYMMETRIX_KOKKOS ON CACHE BOOL "Enable Symmetrix-Kokkos.")
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Set Kokkos_ENABLE_SERIAL.")
set(Kokkos_ARCH_NATIVE ON CACHE BOOL "Set Kokkos_ARCH_NATIVE.")
set(Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION ON CACHE BOOL "Set Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION.")
set(KokkosKernels_INST_DOUBLE OFF CACHE BOOL "Disable explicit instantiation of double kernels.")
set(KokkosKernels_INST_LAYOUTLEFT OFF CACHE BOOL "Disable explicit instantiation of layoutleft kernels.")

# check for cuda
include(CheckLanguage)
check_language(CUDA)
set(_cuda_found FALSE)
if(CMAKE_CUDA_COMPILER)
  set(_cuda_found TRUE)
endif()
if(_cuda_found)
  message(STATUS "Symmetrix: CUDA found.")
  execute_process(COMMAND nvidia-smi -L RESULT_VARIABLE _gpu_found OUTPUT_QUIET ERROR_QUIET)
  if(NOT DEFINED Kokkos_ENABLE_CUDA AND (_gpu_found EQUAL 0 OR DEFINED CMAKE_CUDA_ARCHITECTURES))
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Set Kokkos_ENABLE_CUDA.")
    set(SYMMETRIX_SPHERICART_CUDA ON CACHE BOOL "Enable SpheriCart-CUDA.")
  endif()
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(SYMMETRIX_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})
  elseif(_gpu_found EQUAL 0)
    set(SYMMETRIX_CUDA_ARCHITECTURES native)
  else()
    # No GPU to detect and no architecture given. A fallback like all-major is not
    # safe: its contents depend on the CMake/CUDA versions and can include archs
    # below sm_60, which the CUDA kernels do not support (double atomicAdd).
    message(FATAL_ERROR
      "Symmetrix: found a CUDA compiler (${CMAKE_CUDA_COMPILER}) but no GPU "
      "(nvidia-smi failed), so the GPU architecture cannot be detected. "
      "Specify it explicitly (for example 80 for A100 or 90 for H100; sm_60 or newer is required):\n"
      "  cmake: -DCMAKE_CUDA_ARCHITECTURES=80\n"
      "  pip:   -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80\n"
      "To build without CUDA instead, pass -DCMAKE_CUDA_COMPILER=OFF "
      "(pip: -Ccmake.define.CMAKE_CUDA_COMPILER=OFF).")
  endif()
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

if(SYMMETRIX_METAL OR SYMMETRIX_ACCELERATE)
    foreach(dep IN ITEMS ../libsymmetrix/external/gpu-lite ../libsymmetrix/external/json
                         ../libsymmetrix/external/sphericart external/pybind11)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${dep}/CMakeLists.txt")
            message(FATAL_ERROR "Missing submodule ${dep}. From the repository root run "
                "'git submodule update --init --recursive' and retry the build.")
        endif()
    endforeach()
endif()

# libsymmetrix compiles the PolarMACE CPU evaluator before the Python bindings.
if(APPLE AND (SYMMETRIX_ACCELERATE OR SYMMETRIX_METAL) AND EXISTS "$ENV{CONDA_PREFIX}/lib/libomp.dylib")
    if(NOT OpenMP_ROOT)
        set(OpenMP_ROOT "$ENV{CONDA_PREFIX}")
    endif()
    set(_symmetrix_conda_omp ON)
endif()

add_subdirectory(../libsymmetrix ${CMAKE_CURRENT_BINARY_DIR}/libsymmetrix)

add_subdirectory(external/pybind11)

if(_symmetrix_conda_omp)
    # Prefer the same OpenMP runtime in either torch import order. Resolve
    # both installed and directly loaded extensions without a build-host path.
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    list(PREPEND CMAKE_INSTALL_RPATH "@loader_path/../torch/lib"
        "@executable_path/../lib/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages/torch/lib"
        "@loader_path/../../.." "@executable_path/../lib")
endif()

if(SYMMETRIX_METAL)
    enable_language(OBJCXX)
    function(symmetrix_metal_target target)
        set_target_properties(${target} PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(${target} PRIVATE "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
    endfunction()
endif()
add_subdirectory(source/cpp/mace_foundation)
add_subdirectory(source/cpp/mace_polar)
add_subdirectory(source/cpp/nequip_foundation)

set(SYMMETRIX_BINDINGS
    source/cpp/cubic_spline.cpp
    source/cpp/cubic_spline_set.cpp
    source/cpp/mace.cpp
    source/cpp/mace_polar.cpp
    source/cpp/multilayer_perceptron.cpp
    source/cpp/multivariate_polynomial.cpp
    source/cpp/nequip.cpp
    source/cpp/spherical_harmonic.cpp
    source/cpp/tools.cpp
    source/cpp/zbl.cpp)

set(SYMMETRIX_BINDINGS_KOKKOS
    source/cpp/cubic_spline_kokkos.cpp
    source/cpp/cubic_spline_set_kokkos.cpp
    source/cpp/mace_kokkos.cpp
    source/cpp/multilayer_perceptron_kokkos.cpp
    source/cpp/multivariate_polynomial_kokkos.cpp
    source/cpp/nequip_kokkos.cpp
    # source/spherical_harmonic_kokkos.cpp
    source/cpp/tools_kokkos.cpp
    source/cpp/zbl_kokkos.cpp)

if(SYMMETRIX_KOKKOS)
    message(STATUS "Symmetrix will have Kokkos support.")
    list(APPEND SYMMETRIX_BINDINGS ${SYMMETRIX_BINDINGS_KOKKOS})
endif()

pybind11_add_module(symmetrix_bindings MODULE ${SYMMETRIX_BINDINGS} source/cpp/symmetrix.cpp)
set_target_properties(symmetrix_bindings PROPERTIES OUTPUT_NAME symmetrix)
target_link_libraries(symmetrix_bindings PRIVATE symmetrix)
if(NOT APPLE)
    target_link_options(symmetrix_bindings PRIVATE -Wl,--exclude-libs,ALL)
endif()
if(SYMMETRIX_KOKKOS)
    target_compile_definitions(symmetrix_bindings PRIVATE SYMMETRIX_KOKKOS)
    target_link_libraries(symmetrix_bindings PRIVATE Kokkos::kokkos)
endif()

install(TARGETS symmetrix_bindings DESTINATION symmetrix)
