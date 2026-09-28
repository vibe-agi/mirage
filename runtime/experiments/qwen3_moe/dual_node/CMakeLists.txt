# Private same-model demand control; shared transport and public Runtime stay unchanged.
add_library(mirage_qwen3_route_wire STATIC route_wire.cpp)
target_link_libraries(mirage_qwen3_route_wire PUBLIC mirage_expert_transport)
target_compile_options(mirage_qwen3_route_wire PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_qwen3_route_wire_test route_wire_test.cpp)
target_link_libraries(mirage_qwen3_route_wire_test PRIVATE mirage_qwen3_route_wire)
target_compile_options(mirage_qwen3_route_wire_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_qwen3_route_wire_test COMMAND mirage_qwen3_route_wire_test)
set_tests_properties(mirage_qwen3_route_wire_test PROPERTIES TIMEOUT 30)

# Exercise the real Store's row lifetime with only external Owner/Driver fakes.
add_executable(mirage_qwen3_cluster_store_lifecycle_test cluster_store_lifecycle_test.cpp)
target_include_directories(mirage_qwen3_cluster_store_lifecycle_test BEFORE PRIVATE
  ../../../backends/deepgemm_aot/tests/fakes ../../../src ../../../modules/model_runtime)
target_link_libraries(mirage_qwen3_cluster_store_lifecycle_test PRIVATE
  mirage_model_runtime_candidate mirage_qwen3_route_wire mirage_sha256
  nlohmann_json::nlohmann_json Threads::Threads)
target_compile_options(mirage_qwen3_cluster_store_lifecycle_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_qwen3_cluster_store_lifecycle_test COMMAND mirage_qwen3_cluster_store_lifecycle_test)
set_tests_properties(mirage_qwen3_cluster_store_lifecycle_test PROPERTIES TIMEOUT 30)

add_library(mirage_qwen3_cluster_store STATIC cluster_store.cpp owner_executor.cpp)
target_include_directories(mirage_qwen3_cluster_store PRIVATE ../../../src)
target_link_libraries(mirage_qwen3_cluster_store PUBLIC mirage_model_runtime_candidate
  PRIVATE mirage_qwen3_route_wire mirage_qwen3_routed_plugin mirage_sha256
  CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_qwen3_cluster_store PRIVATE -Wall -Wextra -Wpedantic -Werror)

option(MIRAGE_QWEN3_RDMA_CONTROL "Use native RC in the private Qwen Owner experiment" OFF)
if(MIRAGE_QWEN3_RDMA_CONTROL)
  if(NOT TARGET mirage_expert_rdma)
    message(FATAL_ERROR "Qwen native RC requires MIRAGE_BUILD_RDMA_PEER=ON")
  endif()
  target_link_libraries(mirage_qwen3_cluster_store PRIVATE mirage_expert_rdma)
  target_compile_definitions(mirage_qwen3_cluster_store PUBLIC MIRAGE_QWEN3_RDMA_CONTROL=1)
endif()
