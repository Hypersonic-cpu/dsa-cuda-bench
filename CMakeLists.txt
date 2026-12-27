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
# Keep upstream worktrees pristine. Patch only build-local copies.
set(deps "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(staged "${CMAKE_CURRENT_BINARY_DIR}/compat")
set(tl_cutlass "${deps}/tilelang/3rdparty/cutlass/include")
set(flash_cutlass "${deps}/flashmla/csrc/cutlass/include")
set(dg_cutlass "${deps}/deepgemm/third-party/cutlass/include")
foreach(dir IN ITEMS "${tl_cutlass}" "${flash_cutlass}" "${dg_cutlass}")
    if(NOT EXISTS "${dir}/cutlass/cutlass.h")
        message(FATAL_ERROR "Missing ${dir}. Run scripts/init_deps.sh from the repository root.")
    endif()
endforeach()

set(sparse flashmla/csrc/sm90/decode/sparse_fp8)
file(GLOB_RECURSE compat_files CONFIGURE_DEPENDS RELATIVE "${deps}"
    "${deps}/deepgemm/deep_gemm/include/deep_gemm/common/math.cuh"
    "${deps}/${sparse}/*" "${deps}/tilelang/src/tl_templates/*")
foreach(file IN LISTS compat_files)
    configure_file("${deps}/${file}" "${staged}/${file}" COPYONLY)
endforeach()
set(compat_patch "${CMAKE_CURRENT_SOURCE_DIR}/codegen/patches/cuda_build.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${compat_patch}")
find_program(PATCH_EXECUTABLE patch REQUIRED)
execute_process(COMMAND "${PATCH_EXECUTABLE}" --batch -p1 -i "${compat_patch}"
    WORKING_DIRECTORY "${staged}" COMMAND_ERROR_IS_FATAL ANY)

set(flashmla "${deps}/flashmla/csrc")
set(flash_kernel "${staged}/${sparse}/splitkv_mla.cu")
target_sources(dsa_bench PRIVATE "${flash_kernel}"
    "${flashmla}/smxx/mla_combine.cu" "${flashmla}/smxx/get_mla_metadata.cu")
set_source_files_properties("${flash_kernel}" PROPERTIES
    COMPILE_OPTIONS "--expt-relaxed-constexpr;--use_fast_math")
set_source_files_properties(${kernel_sources} src/launchers.cu PROPERTIES
    INCLUDE_DIRECTORIES "${tl_cutlass}")
target_include_directories(dsa_bench PRIVATE include "${generated}"
    "${staged}/tilelang/src" "${deps}/tilelang/src" "${flashmla}" "${flash_cutlass}")
target_link_libraries(dsa_bench PRIVATE CUDA::cuda_driver CUDA::cudart)
target_compile_options(dsa_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_90a,code=[sm_90a,compute_90a]>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177>
)

target_sources(dsa_bench PRIVATE src/paged_indexer.cu)
set_source_files_properties(src/paged_indexer.cu PROPERTIES
    INCLUDE_DIRECTORIES "${dg_cutlass};${staged}/deepgemm/deep_gemm/include;${deps}/deepgemm/deep_gemm/include"
    COMPILE_OPTIONS "--expt-relaxed-constexpr;--use_fast_math")
