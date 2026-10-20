cmake_minimum_required(VERSION 3.24)

# This directory remains independently buildable for fast host-only lifecycle
# tests, but the Main Runtime also includes it as a subdirectory. Do not open a
# nested project or rebuild shared Registry sources in that integrated mode.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_model_runtime_candidate LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(nlohmann_json 3.12.0 CONFIG REQUIRED)
endif()

if(NOT TARGET mirage_sha256)
  find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
  add_library(mirage_sha256 STATIC ../../src/sha256.cpp)
  target_link_libraries(mirage_sha256 PUBLIC OpenSSL::Crypto)
  target_compile_options(mirage_sha256 PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

add_library(
  mirage_model_runtime_candidate STATIC
  model_package_loader.cpp
  model_package_plan.cpp
  model_runtime.cpp
  package_runtime_adapter.cpp
)

add_library(mirage_token_backend_service STATIC token_backend_service.cpp)
target_include_directories(mirage_token_backend_service
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(mirage_token_backend_service
  PUBLIC nlohmann_json::nlohmann_json)
target_compile_options(mirage_token_backend_service PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Sessionful token backend (protocol v2): committed histories, prefix keep,
# rollback, cancel. Host-only; targets implement SlotModel.
find_package(Threads REQUIRED)
add_library(mirage_session_backend_service STATIC
  session_backend_service.cpp cursor_backend_service.cpp)
target_include_directories(mirage_session_backend_service
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(mirage_session_backend_service
  PUBLIC nlohmann_json::nlohmann_json Threads::Threads)
target_compile_features(mirage_session_backend_service PUBLIC cxx_std_20)
target_compile_options(mirage_session_backend_service PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
target_include_directories(
  mirage_model_runtime_candidate
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
         ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src
)
target_compile_options(
  mirage_model_runtime_candidate PRIVATE -Wall -Wextra -Wpedantic -Werror
)

if(TARGET mirage_kernel_registry)
  set(MIRAGE_MODEL_RUNTIME_REGISTRY_TARGET mirage_kernel_registry)
else()
  add_library(
    mirage_model_runtime_candidate_registry STATIC
    ../../src/kernel_plugin.cpp
  )
  target_include_directories(
    mirage_model_runtime_candidate_registry
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  )
  target_compile_options(
    mirage_model_runtime_candidate_registry
    PRIVATE -Wall -Wextra -Wpedantic -Werror
  )
  set(MIRAGE_MODEL_RUNTIME_REGISTRY_TARGET
      mirage_model_runtime_candidate_registry)
endif()

target_link_libraries(
  mirage_model_runtime_candidate
  PUBLIC ${MIRAGE_MODEL_RUNTIME_REGISTRY_TARGET}
  PRIVATE mirage_sha256 nlohmann_json::nlohmann_json
)
if(TARGET mirage_package_runtime)
  target_compile_definitions(mirage_model_runtime_candidate PRIVATE MIRAGE_HAS_NATIVE_PACKAGE_RUNTIME=1)
  target_link_libraries(
    mirage_model_runtime_candidate PUBLIC mirage_package_runtime)
endif()

enable_testing()
add_executable(mirage_model_package_plan_test tests/model_package_plan_test.cpp)
target_link_libraries(mirage_model_package_plan_test
                     PRIVATE mirage_model_runtime_candidate nlohmann_json::nlohmann_json)
target_compile_options(mirage_model_package_plan_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_model_package_plan_test COMMAND mirage_model_package_plan_test)

add_executable(mirage_model_package_native_harness tests/model_package_native_harness.cpp)
target_link_libraries(mirage_model_package_native_harness PRIVATE mirage_model_runtime_candidate)
target_compile_options(mirage_model_package_native_harness
                       PRIVATE -Wall -Wextra -Wpedantic -Werror)
# Test-only external filesystem seam. Production native applications keep the
# real libc calls and do not acquire a test hook or additional Runtime API.
set(MIRAGE_RESIDENT_CACHE_TEST_ENV)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_definitions(mirage_model_package_native_harness PRIVATE
                             MIRAGE_TEST_RESIDENT_CACHE_ADVICE=1)
  target_link_options(mirage_model_package_native_harness PRIVATE
                      -Wl,--wrap=pread -Wl,--wrap=posix_fadvise)
  set(MIRAGE_RESIDENT_CACHE_TEST_ENV "MIRAGE_NATIVE_RESIDENT_CACHE_TEST=1")
endif()
# Python builds genuine portable Packages and local Bindings for this test;
# the invoked native Runtime does not link or execute Python.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
get_filename_component(MIRAGE_MODEL_PACKAGE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
add_test(NAME mirage_model_package_native_test
         COMMAND ${CMAKE_COMMAND} -E env
                 ${MIRAGE_RESIDENT_CACHE_TEST_ENV}
                 "MIRAGE_NATIVE_MODEL_PACKAGE_TEST=$<TARGET_FILE:mirage_model_package_native_harness>"
                 "PYTHONPATH=${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/src:${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/tests"
                 "PYTHONDONTWRITEBYTECODE=1"
                 ${Python3_EXECUTABLE} -B -m unittest test_model_package_native -v)
set_tests_properties(mirage_model_package_native_test PROPERTIES TIMEOUT 60)

add_executable(
  mirage_model_runtime_candidate_test
  tests/model_runtime_test.cpp
)
target_link_libraries(
  mirage_model_runtime_candidate_test
  PRIVATE mirage_model_runtime_candidate
)
target_compile_options(
  mirage_model_runtime_candidate_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
          # GCC diagnoses the test's intentionally paired malloc/free global
          # new/delete interposer as mismatched.  The interposer is required to
          # prove run() performs no heap allocation; Clang does not emit it.
          $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>
)
add_test(
  NAME mirage_model_runtime_candidate_test
  COMMAND mirage_model_runtime_candidate_test
)

add_executable(mirage_token_backend_service_test
  tests/token_backend_service_test.cpp)
target_include_directories(mirage_token_backend_service_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(mirage_token_backend_service_test PRIVATE
  mirage_token_backend_service)
target_compile_options(mirage_token_backend_service_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_token_backend_service_test
  COMMAND mirage_token_backend_service_test)

add_executable(mirage_session_backend_service_test
  tests/session_backend_service_test.cpp)
target_include_directories(mirage_session_backend_service_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(mirage_session_backend_service_test PRIVATE
  mirage_session_backend_service)
target_compile_options(mirage_session_backend_service_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_session_backend_service_test
  COMMAND mirage_session_backend_service_test)

add_executable(mirage_cursor_backend_service_test tests/cursor_backend_service_test.cpp)
target_link_libraries(mirage_cursor_backend_service_test PRIVATE mirage_session_backend_service)
target_compile_options(mirage_cursor_backend_service_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_cursor_backend_service_test COMMAND mirage_cursor_backend_service_test)
add_executable(mirage_cursor_backend_harness tests/cursor_backend_harness.cpp)
target_link_libraries(mirage_cursor_backend_harness PRIVATE mirage_session_backend_service)
target_compile_options(mirage_cursor_backend_harness PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_dependencies(mirage_cursor_backend_service_test mirage_cursor_backend_harness)
target_compile_definitions(mirage_cursor_backend_service_test PRIVATE
  MIRAGE_CURSOR_HARNESS_PATH="$<TARGET_FILE:mirage_cursor_backend_harness>")
set_tests_properties(mirage_cursor_backend_service_test PROPERTIES TIMEOUT 60)


add_executable(
  mirage_package_runtime_adapter_test
  tests/package_runtime_adapter_test.cpp
)
target_link_libraries(
  mirage_package_runtime_adapter_test
  PRIVATE mirage_model_runtime_candidate
)
target_compile_options(
  mirage_package_runtime_adapter_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)
add_test(
  NAME mirage_package_runtime_adapter_test
  COMMAND mirage_package_runtime_adapter_test
)

add_executable(mirage_decode_schedule_test tests/decode_schedule_test.cpp)
target_include_directories(mirage_decode_schedule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(mirage_decode_schedule_test PRIVATE cxx_std_20)
target_compile_options(mirage_decode_schedule_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_decode_schedule_test COMMAND mirage_decode_schedule_test)

# Host-only private observation contract; fake PackageRuntime supplies the real
# ABI, while this separately compiled adapter enables the acceptance-only hook.
add_executable(mirage_package_runtime_observation_test
  package_runtime_adapter.cpp tests/package_runtime_observation_test.cpp)
target_compile_features(mirage_package_runtime_observation_test PRIVATE cxx_std_20)
target_compile_definitions(mirage_package_runtime_observation_test PRIVATE MIRAGE_EXPERIMENT_STORE_AUDIT=1)
target_include_directories(mirage_package_runtime_observation_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(mirage_package_runtime_observation_test PRIVATE ${MIRAGE_MODEL_RUNTIME_REGISTRY_TARGET})
target_compile_options(mirage_package_runtime_observation_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_package_runtime_observation_test COMMAND mirage_package_runtime_observation_test)

# Keep the generic Runtime independently host-testable.  In the shared Runtime
# tree CUDA::cudart already exists, so the production CUDA ExecutionPlatform is
# part of the normal build; standalone users can opt in explicitly.
set(MIRAGE_MODEL_RUNTIME_CUDA_DEFAULT OFF)
if(TARGET CUDA::cudart)
  set(MIRAGE_MODEL_RUNTIME_CUDA_DEFAULT ON)
endif()
option(
  MIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM
  "Build the native CUDA ExecutionPlatform adapter"
  ${MIRAGE_MODEL_RUNTIME_CUDA_DEFAULT}
)
if(MIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM)
  add_subdirectory(cuda)
endif()

if(TARGET mirage_package_runtime AND TARGET mirage_cuda_runtime_api)
  add_executable(mirage_model_package_routed_harness tests/model_package_routed_harness.cu)
  target_link_libraries(mirage_model_package_routed_harness PRIVATE
                       mirage_model_runtime_candidate mirage_cuda_runtime_api
                       mirage_package_runtime nlohmann_json::nlohmann_json)
  # Observe the real direct-pread syscall boundary in the test binary only.
  target_link_options(mirage_model_package_routed_harness PRIVATE -Wl,--wrap=pread)
  add_test(NAME mirage_model_package_routed_test
           COMMAND ${CMAKE_COMMAND} -E env
                   "MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST=$<TARGET_FILE:mirage_model_package_routed_harness>"
                   "PYTHONPATH=${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/src:${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/tests"
                   "PYTHONDONTWRITEBYTECODE=1"
                   ${Python3_EXECUTABLE} -B -m unittest test_model_package_native_routed -v)
  # Each malformed-package child is independently bounded to five seconds;
  # allow the complete negative matrix to report its actual failing cases.
  set_tests_properties(mirage_model_package_routed_test PROPERTIES TIMEOUT 180 LABELS "cuda;hardware")

  # Private external-CUDA failure injection, never linked into the ordinary
  # Runtime or the accepted numerical experiment binaries.
  option(MIRAGE_BUILD_POOL_POST_CREATE_EXPERIMENT
         "Build the private two-Pool post-create cleanup experiment" OFF)
  if(MIRAGE_BUILD_POOL_POST_CREATE_EXPERIMENT)
    add_executable(mirage_model_package_pool_failure_harness
                   tests/model_package_routed_harness.cu tests/pool_post_create_audit.cpp)
    target_compile_definitions(mirage_model_package_pool_failure_harness PRIVATE
                               MIRAGE_EXPERIMENT_POOL_POST_CREATE=1)
    target_compile_options(mirage_model_package_pool_failure_harness PRIVATE
                           "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>")
    # Reuse the existing pure direct-call ledger without moving its source or
    # making it a public Runtime Interface. Only this experiment includes it.
    target_include_directories(mirage_model_package_pool_failure_harness PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/glm_moe_dsa/layer0_runtime)
    target_link_libraries(mirage_model_package_pool_failure_harness PRIVATE
                          mirage_model_runtime_candidate mirage_cuda_runtime_api
                          mirage_package_runtime nlohmann_json::nlohmann_json)
    foreach(symbol IN ITEMS pread posix_memalign free cudaHostRegister cudaHostUnregister
                            cudaHostGetDevicePointer cudaMallocManaged cudaMalloc cudaFree
                            cudaHostAlloc cudaFreeHost)
      target_link_options(mirage_model_package_pool_failure_harness PRIVATE "-Wl,--wrap=${symbol}")
    endforeach()
    add_test(NAME mirage_model_package_pool_failure_test
             COMMAND ${CMAKE_COMMAND} -E env
                     "MIRAGE_NATIVE_POOL_FAILURE_TEST=$<TARGET_FILE:mirage_model_package_pool_failure_harness>"
                     "PYTHONPATH=${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/src:${MIRAGE_MODEL_PACKAGE_REPO_ROOT}/tests"
                     "PYTHONDONTWRITEBYTECODE=1"
                     ${Python3_EXECUTABLE} -B -m unittest test_model_package_pool_failure -v)
    set_tests_properties(mirage_model_package_pool_failure_test PROPERTIES
                         TIMEOUT 240 LABELS "cuda;hardware;experiment")
  endif()
endif()

add_executable(mirage_joint_session_engine_test tests/joint_session_engine_test.cpp)
target_link_libraries(mirage_joint_session_engine_test PRIVATE mirage_session_backend_service)
target_compile_options(mirage_joint_session_engine_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_joint_session_engine_test COMMAND mirage_joint_session_engine_test)
