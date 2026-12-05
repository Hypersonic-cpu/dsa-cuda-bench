cmake_minimum_required(VERSION 3.24)
project(dsa_bench LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.8 REQUIRED)
set(generated "${CMAKE_CURRENT_SOURCE_DIR}/generated/sm90a")
set(kernels indexer clean_logits topk sparse_mla)
file(READ "${generated}/manifest.json" manifest)
file(SHA256 "${generated}/kernel_abi.cuh" abi_hash)
string(JSON expected_abi_hash GET "${manifest}" abi_sha256)
if(NOT abi_hash STREQUAL expected_abi_hash)
    message(FATAL_ERROR "Generated kernel_abi.cuh does not match the TileLang manifest")
endif()

foreach(kernel IN LISTS kernels)
    set(source "${generated}/${kernel}.cu")
    file(SHA256 "${source}" source_hash)
    string(JSON expected_hash GET "${manifest}" kernels "${kernel}" sha256)
    if(NOT source_hash STREQUAL expected_hash)
        message(FATAL_ERROR "Generated ${kernel}.cu does not match the TileLang manifest")
    endif()
    list(APPEND kernel_sources "${source}")
    string(JSON num_flags LENGTH "${manifest}" kernels "${kernel}" nvcc_options)
    if(num_flags GREATER 0)
        math(EXPR last_flag "${num_flags} - 1")
        foreach(index RANGE ${last_flag})
            string(JSON flag GET "${manifest}" kernels "${kernel}" nvcc_options "${index}")
            set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_OPTIONS "${flag}")
        endforeach()
    endif()
endforeach()

add_executable(dsa_bench src/main.cu src/launchers.cu src/inputs.cc src/validation.cc ${kernel_sources})
set_target_properties(dsa_bench PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
    CUDA_ARCHITECTURES OFF
    CUDA_RUNTIME_LIBRARY Shared
)
target_include_directories(dsa_bench PRIVATE include "${generated}"
    third_party/tilelang/src third_party/cutlass/include)
target_link_libraries(dsa_bench PRIVATE CUDA::cuda_driver CUDA::cudart)
target_compile_options(dsa_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_90a,code=[sm_90a,compute_90a]>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177>
)
