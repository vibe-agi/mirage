cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_cuda_execution_platform LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

if(NOT TARGET mirage_model_runtime_candidate)
  # Parent ModelRuntime is a subdirectory here, so its standalone-only
  # find_package does not run. Resolve the dependency at this owning scope.
  if(NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json 3.12.0 CONFIG REQUIRED)
  endif()
  add_subdirectory(.. "${CMAKE_CURRENT_BINARY_DIR}/model_runtime")
endif()

add_library(
  mirage_cuda_execution_platform STATIC
  cuda_execution_platform.cpp
)
target_include_directories(
  mirage_cuda_execution_platform
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
         ${CMAKE_CURRENT_SOURCE_DIR}/..
         ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
)
target_link_libraries(
  mirage_cuda_execution_platform PUBLIC mirage_model_runtime_candidate
)
target_compile_options(
  mirage_cuda_execution_platform PRIVATE -Wall -Wextra -Wpedantic -Werror
)

enable_testing()
add_executable(
  mirage_cuda_execution_platform_test
  tests/cuda_execution_platform_test.cpp
)
target_link_libraries(
  mirage_cuda_execution_platform_test PRIVATE mirage_cuda_execution_platform
)
target_compile_options(
  mirage_cuda_execution_platform_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
          $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>
)
add_test(
  NAME mirage_cuda_execution_platform_test
  COMMAND mirage_cuda_execution_platform_test
)

# Compile the real cudart adapter against external SDK/POSIX stand-ins, not a
# second memory-policy implementation. The wrapper confines tracing macros to
# this test TU; production sources/compile properties remain untouched.
add_executable(mirage_cuda_host_memory_policy_test
  tests/policy_fakes/adapter_under_test.cpp
  tests/host_memory_policy_test.cpp)
target_compile_features(mirage_cuda_host_memory_policy_test PRIVATE cxx_std_20)
target_include_directories(mirage_cuda_host_memory_policy_test PRIVATE
  tests/policy_fakes ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mirage_cuda_host_memory_policy_test PRIVATE mirage_cuda_execution_platform)
target_compile_options(mirage_cuda_host_memory_policy_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_cuda_host_memory_policy_test COMMAND mirage_cuda_host_memory_policy_test)
set_tests_properties(mirage_cuda_host_memory_policy_test PROPERTIES TIMEOUT 30)

# Real graph adapter/platform, fake only the external Runtime SDK. Do not
# additionally link cudart: this wrapper compiles the actual production TU.
add_executable(mirage_cuda_graph_api_test
  tests/graph_api_test.cpp tests/graph_fakes/adapter_under_test.cpp)
target_compile_features(mirage_cuda_graph_api_test PRIVATE cxx_std_20)
target_include_directories(mirage_cuda_graph_api_test BEFORE PRIVATE
  tests/graph_fakes ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mirage_cuda_graph_api_test PRIVATE mirage_cuda_execution_platform)
target_compile_options(mirage_cuda_graph_api_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_cuda_graph_api_test COMMAND mirage_cuda_graph_api_test)
set_tests_properties(mirage_cuda_graph_api_test PROPERTIES TIMEOUT 30)

set(MIRAGE_CUDART_ADAPTER_DEFAULT OFF)
if(TARGET CUDA::cudart)
  set(MIRAGE_CUDART_ADAPTER_DEFAULT ON)
endif()
option(
  MIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART
  "Build the direct cudart adapter and hardware smoke test"
  ${MIRAGE_CUDART_ADAPTER_DEFAULT}
)
if(MIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART)
  find_package(CUDAToolkit REQUIRED)
  if(TARGET mirage_package_runtime)
    add_library(mirage_resident_decode_store STATIC resident_decode_store.cpp)
    target_compile_features(mirage_resident_decode_store PUBLIC cxx_std_20)
    target_include_directories(mirage_resident_decode_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(mirage_resident_decode_store PUBLIC mirage_model_runtime_candidate
      PRIVATE mirage_package_runtime CUDA::cuda_driver)
    target_compile_options(mirage_resident_decode_store PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_executable(mirage_resident_decode_store_plan_test tests/resident_decode_store_plan_test.cpp)
    target_link_libraries(mirage_resident_decode_store_plan_test PRIVATE mirage_resident_decode_store)
    target_compile_options(mirage_resident_decode_store_plan_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME mirage_resident_decode_store_plan_test COMMAND mirage_resident_decode_store_plan_test)
  endif()
  add_library(
    mirage_cuda_runtime_api STATIC
    cuda_runtime_api.cpp
  )
  target_include_directories(
    mirage_cuda_runtime_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_definitions(mirage_cuda_runtime_api PRIVATE MIRAGE_CUDA_GRAPH_RUNTIME=1)
  target_link_libraries(
    mirage_cuda_runtime_api PUBLIC CUDA::cudart mirage_cuda_execution_platform
  )
  target_compile_options(
    mirage_cuda_runtime_api PRIVATE -Wall -Wextra -Wpedantic -Werror
  )

  add_executable(
    mirage_cuda_runtime_smoke_test
    tests/cuda_runtime_smoke_test.cpp
  )
  target_link_libraries(
    mirage_cuda_runtime_smoke_test PRIVATE mirage_cuda_runtime_api
  )
  target_compile_options(
    mirage_cuda_runtime_smoke_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  )
  add_test(
    NAME mirage_cuda_runtime_smoke_test
    COMMAND mirage_cuda_runtime_smoke_test
  )
  set_tests_properties(
    mirage_cuda_runtime_smoke_test PROPERTIES LABELS "cuda;hardware"
  )
endif()
