cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_expert_transport LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  enable_testing()
endif()
find_package(Threads REQUIRED)
if(NOT TARGET mirage_sha256)
  find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
  add_library(mirage_sha256 STATIC ../../src/sha256.cpp)
  target_link_libraries(mirage_sha256 PUBLIC OpenSSL::Crypto)
  target_compile_options(mirage_sha256 PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_library(mirage_expert_transport STATIC transport.cpp peer_connection.cpp)
target_include_directories(mirage_expert_transport PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../src)
target_compile_options(mirage_expert_transport PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mirage_expert_transport PRIVATE mirage_sha256)
add_executable(mirage_expert_transport_test transport_test.cpp)
target_link_libraries(mirage_expert_transport_test PRIVATE mirage_expert_transport Threads::Threads)
target_compile_options(mirage_expert_transport_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_expert_transport_test COMMAND mirage_expert_transport_test)
set_tests_properties(mirage_expert_transport_test PROPERTIES TIMEOUT 20)

# Keep the existing reader/socket boundary checks when building this shared
# transport alone; the compatibility header also exercises the old GLM callers.
add_executable(mirage_expert_peer_connection_test
  ../../experiments/glm_moe_dsa/dual_node/peer_connection_test.cpp)
target_link_libraries(mirage_expert_peer_connection_test PRIVATE
  mirage_expert_transport Threads::Threads)
target_compile_options(mirage_expert_peer_connection_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_expert_peer_connection_test COMMAND mirage_expert_peer_connection_test)
set_tests_properties(mirage_expert_peer_connection_test PROPERTIES TIMEOUT 20)

# Bounded native experiment, deliberately not enabled in the model runtime yet.
option(MIRAGE_BUILD_RDMA_PEER "Build the Linux RC peer and CPU-only Qwen probe" OFF)
if(MIRAGE_BUILD_RDMA_PEER)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The native RDMA experiment requires Linux")
  endif()
  find_path(MIRAGE_RDMA_INCLUDE rdma/rdma_cma.h REQUIRED)
  find_library(MIRAGE_RDMACM_LIBRARY rdmacm REQUIRED)
  find_library(MIRAGE_IBVERBS_LIBRARY ibverbs REQUIRED)
  add_library(mirage_expert_rdma STATIC rdma_peer.cpp)
  target_include_directories(mirage_expert_rdma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${MIRAGE_RDMA_INCLUDE})
  target_link_libraries(mirage_expert_rdma PUBLIC mirage_expert_transport PRIVATE ${MIRAGE_RDMACM_LIBRARY} ${MIRAGE_IBVERBS_LIBRARY})
  target_compile_options(mirage_expert_rdma PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_peer_rdma_probe
    ../../experiments/qwen3_moe/dual_node/peer_rdma_probe.cpp
    ../../experiments/qwen3_moe/dual_node/route_wire.cpp)
  target_link_libraries(mirage_peer_rdma_probe PRIVATE mirage_expert_rdma Threads::Threads)
  target_compile_options(mirage_peer_rdma_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
