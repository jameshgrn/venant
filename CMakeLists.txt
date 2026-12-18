cmake_minimum_required(VERSION 3.20)
project(venant LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VENANT_ENABLE_METAL "Build Apple Metal GPU backend on macOS" ON)
option(VENANT_ENABLE_CUDA "Build NVIDIA CUDA GPU backend when available" ON)
option(VENANT_NATIVE_ARCH "Optimize CPU Release builds for the local host CPU ISA" ON)
option(VENANT_BUILD_TOOLS "Build native CLI, verification, and benchmark executables" ON)

set(VENANT_HAS_METAL 0)
set(VENANT_HAS_CUDA 0)
set(VENANT_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/venant.metallib")

if(APPLE AND VENANT_ENABLE_METAL)
    enable_language(OBJCXX)
    set(VENANT_HAS_METAL 1)
    add_custom_command(
        OUTPUT "${VENANT_METALLIB}"
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -fno-fast-math
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/solver.metal"
                -o "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
        COMMAND xcrun -sdk macosx metallib "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
                -o "${VENANT_METALLIB}"
        DEPENDS src/solver.metal include/venant/device_pullback.hpp include/venant/tangent.hpp src/muscl.metal include/venant/muscl.hpp include/venant/physics.hpp include/venant/section_table.hpp include/venant/types.hpp
        BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/solver.air"
        VERBATIM
    )
    add_custom_target(venant_shaders DEPENDS "${VENANT_METALLIB}")
endif()

if(VENANT_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(VENANT_HAS_CUDA 1)
    endif()
endif()

find_package(Threads REQUIRED)
set(venant_runtime_sources
    src/model.cpp
    src/cases.cpp
    src/adjoint.cpp
    src/cpu.cpp
)
if(VENANT_HAS_METAL)
    list(APPEND venant_runtime_sources src/metal.mm)
endif()
if(VENANT_HAS_CUDA)
    list(APPEND venant_runtime_sources src/cuda.cu)
endif()

add_library(venant_runtime STATIC ${venant_runtime_sources})
target_include_directories(venant_runtime PUBLIC include)
target_compile_features(venant_runtime PUBLIC cxx_std_20)
target_compile_definitions(venant_runtime PUBLIC
    VENANT_HAS_METAL=${VENANT_HAS_METAL}
    VENANT_HAS_CUDA=${VENANT_HAS_CUDA}
)
set_target_properties(venant_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(venant_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)
# Respect the build host for native Release solves unless disabled for portable
# packaging. Cross-builds retain their toolchain target. Keep IEEE arithmetic
# and finite-state checks.
if(NOT CMAKE_CROSSCOMPILING AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(venant_runtime PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-fno-math-errno -ffp-contract=off>)
    if(VENANT_NATIVE_ARCH)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(venant_runtime PRIVATE
                $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-march=native -mprefer-vector-width=512>)
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            target_compile_options(venant_runtime PRIVATE
                $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-mcpu=native>)
        endif()
    endif()
endif()

target_link_libraries(venant_runtime PRIVATE Threads::Threads)

if(VENANT_HAS_METAL)
    set_target_properties(venant_runtime PROPERTIES
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED YES
    )
    target_compile_options(venant_runtime PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Wpedantic -fobjc-arc>
    )
    target_link_libraries(venant_runtime PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(VENANT_HAS_CUDA)
    set_target_properties(venant_runtime PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
    )
    target_compile_options(venant_runtime PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
    )
    target_link_libraries(venant_runtime PUBLIC CUDA::cudart)
endif()

add_library(venant_c SHARED src/c_api.cpp)
target_compile_options(venant_c PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(venant_c PRIVATE VENANT_DEFAULT_METALLIB="${VENANT_METALLIB}")
target_link_libraries(venant_c PRIVATE venant_runtime)
if(VENANT_HAS_METAL)
    add_dependencies(venant_c venant_shaders)
endif()

install(TARGETS venant_c
    LIBRARY DESTINATION venant
    RUNTIME DESTINATION venant
)
if(VENANT_HAS_METAL)
    install(FILES "${VENANT_METALLIB}" DESTINATION venant)
endif()

if(VENANT_BUILD_TOOLS)
add_executable(venant src/main.cpp tests/verification.cpp)
target_compile_options(venant PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(venant PRIVATE VENANT_METALLIB="${VENANT_METALLIB}")
target_link_libraries(venant PRIVATE venant_runtime)
if(VENANT_HAS_METAL)
    add_dependencies(venant venant_shaders)
endif()

add_executable(venant_observed src/observed.cpp)
target_compile_options(venant_observed PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(venant_observed PRIVATE venant_runtime)
if(VENANT_HAS_METAL)
    add_dependencies(venant_observed venant_shaders)
endif()

set(reference_sources benchmarks/accuracy/race.cpp src/cpu.cpp src/model.cpp
    include/venant/model.hpp include/venant/muscl.hpp include/venant/physics.hpp
    include/venant/section_table.hpp include/venant/tangent.hpp include/venant/types.hpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${reference_sources})
set(reference_fingerprint "${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_SYSTEM_PROCESSOR}/${CMAKE_BUILD_TYPE}")
foreach(source IN LISTS reference_sources)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" digest)
    string(APPEND reference_fingerprint "/${digest}")
endforeach()
string(SHA256 reference_id "${reference_fingerprint}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/venant-reference.id" CONTENT "${reference_id}\n")

add_executable(venant_accuracy benchmarks/accuracy/race.cpp)
target_compile_options(venant_accuracy PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(venant_accuracy PRIVATE VENANT_REFERENCE_ID="${reference_id}")
target_link_libraries(venant_accuracy PRIVATE venant_runtime)
if(VENANT_HAS_METAL)
    add_dependencies(venant_accuracy venant_shaders)
endif()

add_executable(venant_ritter benchmarks/lisflood/venant_ritter.cpp)
target_compile_options(venant_ritter PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(venant_ritter PRIVATE VENANT_METALLIB="${VENANT_METALLIB}")
target_link_libraries(venant_ritter PRIVATE venant_runtime)
if(VENANT_HAS_METAL)
    add_dependencies(venant_ritter venant_shaders)
endif()

add_executable(venant_stream_probe benchmarks/scaling/stream_probe.cpp)
target_compile_options(venant_stream_probe PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(venant_stream_probe PRIVATE venant_runtime)

enable_testing()
add_test(NAME venant_cpu_verification COMMAND venant verify --backend cpu)
add_test(NAME venant_cpu_second_order_verification COMMAND venant verify --backend cpu --scheme second)
add_test(NAME venant_cpu_order_convergence COMMAND venant_accuracy convergence --cpu)
set_tests_properties(
    venant_cpu_verification
    venant_cpu_second_order_verification
    venant_cpu_order_convergence
    PROPERTIES LABELS "cpu"
)

if(VENANT_HAS_METAL)
    add_test(NAME venant_verification COMMAND venant verify --backend metal)
    add_test(NAME venant_second_order_verification COMMAND venant verify --backend metal --scheme second)
    add_test(NAME venant_order_convergence COMMAND venant_accuracy convergence "${VENANT_METALLIB}")
    set_tests_properties(
        venant_verification
        venant_second_order_verification
        venant_order_convergence
        PROPERTIES LABELS "metal"
    )
endif()

if(VENANT_HAS_CUDA)
    add_test(NAME venant_cuda_verification COMMAND venant verify --backend cuda)
    add_test(NAME venant_cuda_second_order_verification COMMAND venant verify --backend cuda --scheme second)
    add_test(NAME venant_cuda_fp64_verification COMMAND venant verify --backend cuda-fp64)
    add_test(NAME venant_cuda_fp64_second_order_verification COMMAND venant verify --backend cuda-fp64 --scheme second)
    add_test(NAME venant_cuda_order_convergence COMMAND venant_accuracy convergence --cuda)
    add_test(NAME venant_cuda_fp64_order_convergence COMMAND venant_accuracy convergence --cuda-fp64)
    set_tests_properties(
        venant_cuda_verification
        venant_cuda_second_order_verification
        venant_cuda_fp64_verification
        venant_cuda_fp64_second_order_verification
        venant_cuda_order_convergence
        venant_cuda_fp64_order_convergence
        PROPERTIES LABELS "cuda"
    )
endif()
endif()
