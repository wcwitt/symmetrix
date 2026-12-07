cmake_minimum_required(VERSION 3.16)
project(Symmetrix)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "Disable IPO.")

set(SYMMETRIX_ARCHITECTURE_NAME "" CACHE STRING
    "Logical name of this compiled Symmetrix architecture variant.")

# TODO: return to this
set(SYMMETRIX_KOKKOS ON CACHE BOOL "Enable Symmetrix-Kokkos.")
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Set Kokkos_ENABLE_CUDA.")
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

if(NOT SYMMETRIX_ARCHITECTURE_NAME)
  if(_cuda_found)
    set(SYMMETRIX_ARCHITECTURE_NAME "cuda")
  else()
    set(SYMMETRIX_ARCHITECTURE_NAME "cpu")
  endif()
endif()
if(NOT SYMMETRIX_ARCHITECTURE_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR
    "SYMMETRIX_ARCHITECTURE_NAME='${SYMMETRIX_ARCHITECTURE_NAME}' is invalid. "
    "Architecture names must be valid Python identifiers.")
endif()
set(SYMMETRIX_EXTENSION_NAME "_symmetrix_${SYMMETRIX_ARCHITECTURE_NAME}")
message(STATUS "Symmetrix: building architecture '${SYMMETRIX_ARCHITECTURE_NAME}' as ${SYMMETRIX_EXTENSION_NAME}.")

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

add_subdirectory(../libsymmetrix ${CMAKE_CURRENT_BINARY_DIR}/libsymmetrix)

add_subdirectory(external/pybind11)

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
set_target_properties(symmetrix_bindings PROPERTIES OUTPUT_NAME "${SYMMETRIX_EXTENSION_NAME}")
target_compile_definitions(symmetrix_bindings PRIVATE
    SYMMETRIX_PY_MODULE=${SYMMETRIX_EXTENSION_NAME}
    SYMMETRIX_ARCHITECTURE_NAME="${SYMMETRIX_ARCHITECTURE_NAME}")
target_link_libraries(symmetrix_bindings PRIVATE symmetrix)
if(NOT APPLE)
    target_link_options(symmetrix_bindings PRIVATE -Wl,--exclude-libs,ALL)
endif()
if(SYMMETRIX_KOKKOS)
    target_compile_definitions(symmetrix_bindings PRIVATE SYMMETRIX_KOKKOS)
    target_link_libraries(symmetrix_bindings PRIVATE Kokkos::kokkos)
endif()

if(Kokkos_ENABLE_CUDA)
    target_compile_definitions(symmetrix_bindings PRIVATE SYMMETRIX_CUDA_ENABLED)
    set(_symmetrix_cuda_json true)
else()
    set(_symmetrix_cuda_json false)
endif()

set(_architecture_descriptor
    "${CMAKE_CURRENT_BINARY_DIR}/${SYMMETRIX_EXTENSION_NAME}.json")
file(WRITE "${_architecture_descriptor}"
    "{\n"
    "  \"architecture\": \"${SYMMETRIX_ARCHITECTURE_NAME}\",\n"
    "  \"module\": \"${SYMMETRIX_EXTENSION_NAME}\",\n"
    "  \"cuda\": ${_symmetrix_cuda_json},\n"
    "  \"cuda_architectures\": \"${SYMMETRIX_CUDA_ARCHITECTURES}\"\n"
    "}\n")
set(_architecture_manifest "${CMAKE_CURRENT_BINARY_DIR}/architectures.json")
file(WRITE "${_architecture_manifest}"
    "{\n"
    "  \"default\": \"${SYMMETRIX_ARCHITECTURE_NAME}\",\n"
    "  \"architectures\": [\"${SYMMETRIX_ARCHITECTURE_NAME}\"]\n"
    "}\n")

install(TARGETS symmetrix_bindings DESTINATION symmetrix)
install(FILES "${_architecture_descriptor}" "${_architecture_manifest}"
        DESTINATION symmetrix)
