# Shared by the Python extensions and the native LAMMPS pair styles.
option(SYMMETRIX_METAL "Build the native Apple Metal evaluators" OFF)
option(SYMMETRIX_ACCELERATE "Use Apple Accelerate for MACEFoundation CPU products" OFF)
if((SYMMETRIX_METAL OR SYMMETRIX_ACCELERATE) AND NOT APPLE)
  message(FATAL_ERROR "SYMMETRIX_METAL and SYMMETRIX_ACCELERATE require an Apple target")
endif()

if(SYMMETRIX_METAL)
  enable_language(OBJCXX)
endif()

function(symmetrix_metal_target target)
  set_target_properties(${target} PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(${target} PRIVATE "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
endfunction()

function(symmetrix_accelerate_target target)
  target_compile_definitions(${target} PRIVATE MACE_FOUNDATION_ACCELERATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(${target} PRIVATE "-framework Accelerate")
endfunction()
