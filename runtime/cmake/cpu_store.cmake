# Shared host-only store targets. Source paths are relative to this file so
# both runtime/ and runtime/host/ can include it without duplicating sources.
get_filename_component(MIRAGE_CPU_RUNTIME_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
add_executable(mirage_deepseek_v41_attention_profile_test
  "${MIRAGE_CPU_RUNTIME_DIR}/backends/deepseek_v41_ffn/tests/v41_attention_profile_test.cpp")
target_include_directories(mirage_deepseek_v41_attention_profile_test PRIVATE
  "${MIRAGE_CPU_RUNTIME_DIR}/include" "${MIRAGE_CPU_RUNTIME_DIR}/backends/deepseek_v41_ffn/include")
target_compile_options(mirage_deepseek_v41_attention_profile_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_attention_profile_test COMMAND mirage_deepseek_v41_attention_profile_test)
find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)

add_library(mirage_sha256 STATIC "${MIRAGE_CPU_RUNTIME_DIR}/src/sha256.cpp")
target_link_libraries(mirage_sha256 PUBLIC OpenSSL::Crypto)
target_include_directories(mirage_sha256 PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
target_compile_options(mirage_sha256 PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_arena STATIC "${MIRAGE_CPU_RUNTIME_DIR}/src/arena.cpp")
target_include_directories(mirage_arena PUBLIC "${MIRAGE_CPU_RUNTIME_DIR}/include")
target_compile_options(mirage_arena PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Expert store v2 (CPU only): LRU cache + streaming ring, one I/O thread,
# io-uring-direct / direct-pread engines. Host-testable without CUDA.
add_library(
  mirage_expert_store STATIC
  "${MIRAGE_CPU_RUNTIME_DIR}/src/expert_store.cpp"
  "${MIRAGE_CPU_RUNTIME_DIR}/src/io_engine.cpp"
  "${MIRAGE_CPU_RUNTIME_DIR}/src/direct_pread_engine.cpp"
  "${MIRAGE_CPU_RUNTIME_DIR}/src/io_uring_direct_engine.cpp"
)
target_include_directories(mirage_expert_store PUBLIC "${MIRAGE_CPU_RUNTIME_DIR}/include" PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
target_link_libraries(
  mirage_expert_store
  PUBLIC mirage_arena
  PRIVATE mirage_sha256 Threads::Threads
)
target_compile_options(
  mirage_expert_store PRIVATE -Wall -Wextra -Wpedantic -Werror
)

add_executable(mirage_arena_test "${MIRAGE_CPU_RUNTIME_DIR}/tests/arena_test.cpp")
target_link_libraries(mirage_arena_test PRIVATE mirage_arena)
add_test(NAME mirage_arena_test COMMAND mirage_arena_test)

# CPU-only store acceptance (LRU, ring, scan resistance, prefetch, prewarm,
# no allocation after activation). io_uring cases run where it is permitted.
add_executable(mirage_expert_store_test "${MIRAGE_CPU_RUNTIME_DIR}/tests/expert_store_test.cpp")
target_include_directories(mirage_expert_store_test PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
target_link_libraries(mirage_expert_store_test PRIVATE mirage_expert_store Threads::Threads)
target_compile_options(mirage_expert_store_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_expert_store_test COMMAND mirage_expert_store_test)
set_tests_properties(mirage_expert_store_test PROPERTIES TIMEOUT 120)

add_executable(mirage_sha256_test "${MIRAGE_CPU_RUNTIME_DIR}/tests/sha256_test.cpp")
target_include_directories(mirage_sha256_test PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
target_link_libraries(mirage_sha256_test PRIVATE mirage_sha256)
add_test(NAME mirage_sha256_test COMMAND mirage_sha256_test)

add_executable(mirage_strict_json_test "${MIRAGE_CPU_RUNTIME_DIR}/tests/strict_json_test.cpp")
target_include_directories(mirage_strict_json_test PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
target_link_libraries(mirage_strict_json_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(mirage_strict_json_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_strict_json_test COMMAND mirage_strict_json_test)
set_tests_properties(mirage_strict_json_test PROPERTIES TIMEOUT 30)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mirage_io_uring_recovery_test "${MIRAGE_CPU_RUNTIME_DIR}/tests/io_uring_recovery_test.cpp")
  target_include_directories(mirage_io_uring_recovery_test PRIVATE "${MIRAGE_CPU_RUNTIME_DIR}/src")
  target_link_libraries(mirage_io_uring_recovery_test PRIVATE mirage_expert_store)
  target_compile_options(mirage_io_uring_recovery_test PRIVATE
                         -Wall -Wextra -Wpedantic -Werror)
  target_link_options(mirage_io_uring_recovery_test PRIVATE
                      -Wl,--wrap=syscall,--wrap=mmap,--wrap=munmap,--wrap=close)
  add_test(NAME mirage_io_uring_recovery_test COMMAND mirage_io_uring_recovery_test)
  set_tests_properties(mirage_io_uring_recovery_test PROPERTIES TIMEOUT 30)
endif()
