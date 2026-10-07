cmake_minimum_required(VERSION 3.28)
project(mirage_nvfp4_probe LANGUAGES CXX CUDA)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/reference.py")
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "121a")
  message(FATAL_ERROR "This probe requires explicit CMAKE_CUDA_ARCHITECTURES=121a: pinned CUTLASS cooperative kernels compile an assert-only body for plain 121. Hardware remains compute capability 12.1.")
endif()
set(MIRAGE_CUTLASS_SOURCE_DIR "" CACHE PATH "Pinned CUTLASS 0b55a2f691d69981583568fd9eb69687b1f0de8a")
file(SHA256 "${CMAKE_CURRENT_LIST_DIR}/reference.py" MIRAGE_REFERENCE_SHA256)
file(SHA256 "${MIRAGE_CUTLASS_SOURCE_DIR}/LICENSE.txt" LICENSE_HASH)
if(NOT LICENSE_HASH STREQUAL "ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475")
 message(FATAL_ERROR "CUTLASS license does not match dependency receipt")
endif()
file(SHA256 "${MIRAGE_CUTLASS_SOURCE_DIR}/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu" EXAMPLE_HASH)
if(NOT EXAMPLE_HASH STREQUAL "cecd7cfe7f4c32eecc21f0d84b5d9ee5a294dc3170a5bc42b6c0f9f6f353840b")
 message(FATAL_ERROR "CUTLASS example differs from pinned source receipt")
endif()
set(K ${CMAKE_CURRENT_LIST_DIR}/../../../backends/deepseek_v41_ffn)
add_library(mirage_nvfp4 STATIC ${K}/cuda/nvfp4_projection.cu)
target_include_directories(mirage_nvfp4 PUBLIC ${K}/cuda ${MIRAGE_CUTLASS_SOURCE_DIR}/include ${MIRAGE_CUTLASS_SOURCE_DIR}/tools/util/include)
target_compile_options(mirage_nvfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda;-lineinfo;--keep;--keep-dir=${CMAKE_CURRENT_BINARY_DIR}>)
add_executable(mirage_v41_nvfp4_projection_test ${K}/tests/v41_nvfp4_projection_test.cu)
target_link_libraries(mirage_v41_nvfp4_projection_test PRIVATE mirage_nvfp4)
add_executable(mirage_v41_nvfp4_probe probe.cu)
target_link_libraries(mirage_v41_nvfp4_probe PRIVATE mirage_nvfp4)
set(MIRAGE_REFERENCE_FIXTURE "${CMAKE_CURRENT_BINARY_DIR}/reference-fixture.bin")
add_custom_command(OUTPUT "${MIRAGE_REFERENCE_FIXTURE}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_LIST_DIR}/reference_fixture.py"
    --output "${MIRAGE_REFERENCE_FIXTURE}" --reference-sha256 "${MIRAGE_REFERENCE_SHA256}"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/reference.py" "${CMAKE_CURRENT_LIST_DIR}/reference_fixture.py")
add_custom_target(mirage_nvfp4_reference_fixture DEPENDS "${MIRAGE_REFERENCE_FIXTURE}")
set(MIRAGE_IDENTITY "${CMAKE_CURRENT_BINARY_DIR}/native-identity.json")
add_custom_command(OUTPUT "${MIRAGE_IDENTITY}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_LIST_DIR}/binary_identity.py"
    --binary "$<TARGET_FILE:mirage_v41_nvfp4_probe>"
    --ptx "${CMAKE_CURRENT_BINARY_DIR}/nvfp4_projection.ptx"
    --output "${MIRAGE_IDENTITY}"
  DEPENDS mirage_v41_nvfp4_probe "${CMAKE_CURRENT_LIST_DIR}/binary_identity.py")
add_custom_target(mirage_v41_nvfp4_native_identity ALL DEPENDS "${MIRAGE_IDENTITY}")
add_dependencies(mirage_v41_nvfp4_projection_test mirage_nvfp4_reference_fixture mirage_v41_nvfp4_native_identity)
target_compile_definitions(mirage_v41_nvfp4_projection_test PRIVATE
  MIRAGE_NVFP4_IDENTITY_PATH="${MIRAGE_IDENTITY}" MIRAGE_NVFP4_REFERENCE_FIXTURE="${MIRAGE_REFERENCE_FIXTURE}"
  MIRAGE_NVFP4_REFERENCE_SHA256="${MIRAGE_REFERENCE_SHA256}")
target_compile_definitions(mirage_v41_nvfp4_probe PRIVATE
  MIRAGE_NVFP4_IDENTITY_PATH="${MIRAGE_IDENTITY}" MIRAGE_NVFP4_REFERENCE_SHA256="${MIRAGE_REFERENCE_SHA256}")
enable_testing()
add_test(NAME nvfp4_native_identity
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_LIST_DIR}/binary_identity.py"
    --binary "$<TARGET_FILE:mirage_v41_nvfp4_probe>"
    --ptx "${CMAKE_CURRENT_BINARY_DIR}/nvfp4_projection.ptx"
    --output "${MIRAGE_IDENTITY}")
add_test(NAME nvfp4_projection COMMAND mirage_v41_nvfp4_projection_test)
set_tests_properties(nvfp4_native_identity PROPERTIES FIXTURES_SETUP nvfp4_identity)
set_tests_properties(nvfp4_projection PROPERTIES
  DEPENDS nvfp4_native_identity
  FIXTURES_REQUIRED nvfp4_identity
  ENVIRONMENT "MIRAGE_NVFP4_REFERENCE_SHA256=${MIRAGE_REFERENCE_SHA256}")

add_executable(mirage_v41_w4a8_baseline w4a8_baseline.cu ${K}/cuda/fp4_gemv_m1.cu)
target_link_libraries(mirage_v41_w4a8_baseline PRIVATE mirage_nvfp4)
target_compile_options(mirage_v41_w4a8_baseline PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)

set_property(TARGET mirage_v41_w4a8_baseline PROPERTY CUDA_STANDARD 20)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(mirage_v41_w4a8_baseline PRIVATE CUDA::cuda_driver)
