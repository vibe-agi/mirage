# DeepSeek-V4.1 serving pieces in pure host C++ (module V8: the layer-major
# prefill planner and driver, docs/plans/deepseek-v41-agent-design.md §3.4).
# Built in every configuration; the V4.1 harness (mirage_deepseek_v41_serve,
# experiments/deepseek_v41/layer0_ffn) links mirage_deepseek_v41_prefill_driver and
# binds its ports to the CUDA modules (V3 collectives and decode, V5 attention,
# V6 FFN, V7 Expert store, V9 Engram rows, the M8 checkpoint store).
find_package(Threads REQUIRED)

add_executable(mirage_deepseek_v41_pipeline_stage_test tests/pipeline_stage_test.cpp)
target_compile_features(mirage_deepseek_v41_pipeline_stage_test PRIVATE cxx_std_20)
target_compile_options(mirage_deepseek_v41_pipeline_stage_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_pipeline_stage_test COMMAND mirage_deepseek_v41_pipeline_stage_test)
set_tests_properties(mirage_deepseek_v41_pipeline_stage_test PROPERTIES TIMEOUT 30)

# D1: suffix drafts beside DSpark (suffix_drafter.hpp), host only.
add_executable(mirage_deepseek_v41_suffix_drafter_test tests/suffix_drafter_test.cpp)
target_link_libraries(mirage_deepseek_v41_suffix_drafter_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_deepseek_v41_suffix_drafter_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_suffix_drafter_test COMMAND mirage_deepseek_v41_suffix_drafter_test)
set_tests_properties(mirage_deepseek_v41_suffix_drafter_test PROPERTIES TIMEOUT 120)
add_executable(mirage_deepseek_v41_speculation_policy_test tests/speculation_policy_test.cpp)
target_link_libraries(mirage_deepseek_v41_speculation_policy_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_deepseek_v41_speculation_policy_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_speculation_policy_test COMMAND mirage_deepseek_v41_speculation_policy_test)
set_tests_properties(mirage_deepseek_v41_speculation_policy_test PROPERTIES TIMEOUT 60)

add_library(mirage_deepseek_v41_prefill_driver STATIC prefill_plan.cpp prefill_driver.cpp joint_decode_driver.cpp ../dual_node/expert_binding.cpp)
target_compile_features(mirage_deepseek_v41_prefill_driver PUBLIC cxx_std_20)
# prefill_checkpoints.hpp adapts the M8 store (experiments/deepseek_v4/v4_session_state.hpp).
target_include_directories(mirage_deepseek_v41_prefill_driver PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../deepseek_v4
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/deepseek_v41_ffn/include)
target_compile_options(mirage_deepseek_v41_prefill_driver PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Planner: CED cones (design numbers and an independent dependency
# propagation), checkpoint splits, sub-/super-chunk bounds, validate(), Rule H.
add_executable(mirage_deepseek_v41_prefill_plan_test tests/prefill_plan_test.cpp)
target_link_libraries(mirage_deepseek_v41_prefill_plan_test PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_deepseek_v41_prefill_plan_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_prefill_plan_test COMMAND mirage_deepseek_v41_prefill_plan_test)
set_tests_properties(mirage_deepseek_v41_prefill_plan_test PROPERTIES TIMEOUT 120)

# Production serving rejects the unvalidated NVFP4 environment override.  The
# native selector is a Task-5 target-contract decision; this host-only test is
# the negative startup gate for stale shell settings.
add_executable(mirage_deepseek_v41_prefill_backend_selection_test
  tests/prefill_backend_selection_test.cpp)
target_link_libraries(mirage_deepseek_v41_prefill_backend_selection_test
  PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_features(mirage_deepseek_v41_prefill_backend_selection_test PRIVATE cxx_std_20)
target_compile_options(mirage_deepseek_v41_prefill_backend_selection_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_prefill_backend_selection_test
  COMMAND mirage_deepseek_v41_prefill_backend_selection_test)

# Driver on a TP-N toy V4.1 (world 2; group world4: four ranks): layer-major prefill (CED off and on) equals
# stepwise decode; SPMD collectives, Expert store discipline, checkpoints,
# failure path, the gate probe and the M8 store's layer-major API.
add_executable(mirage_deepseek_v41_prefill_driver_test tests/prefill_driver_test.cpp)
target_link_libraries(mirage_deepseek_v41_prefill_driver_test PRIVATE mirage_deepseek_v41_prefill_driver Threads::Threads)
target_compile_options(mirage_deepseek_v41_prefill_driver_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
# Keep the full exact case inventory, but give each independent group the
# original deadline. Serial execution avoids competing with other host tests.
foreach(group IN ITEMS equivalence-plain equivalence-overlap remaining world4 subchunks)
  add_test(NAME mirage_deepseek_v41_prefill_driver_test_${group}
    COMMAND mirage_deepseek_v41_prefill_driver_test ${group})
  set_tests_properties(mirage_deepseek_v41_prefill_driver_test_${group}
    PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE)
endforeach()
# P1a: the deferred attention tails' stream / event protocol as a
# happens-before model (no data race, one collective order, sequential values;
# four negative controls caught). Host only.
add_executable(mirage_deepseek_v41_deferred_tail_model_test tests/deferred_tail_model_test.cpp)
target_compile_features(mirage_deepseek_v41_deferred_tail_model_test PRIVATE cxx_std_20)
target_compile_options(mirage_deepseek_v41_deferred_tail_model_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_deferred_tail_model_test COMMAND mirage_deepseek_v41_deferred_tail_model_test)
# Four rank threads per case: ~380 s on an 18-core host, unsanitized.
set_tests_properties(mirage_deepseek_v41_prefill_driver_test_world4 PROPERTIES TIMEOUT 1800)

# The DSpark drafter as a second ModelRuntime per rank (M3c): activation beside
# the target with shared operands, the draft step driver and per-slot state
# operations. Host-only; the serve binds the CUDA copies, the test memcpy.
add_library(mirage_deepseek_v41_dspark_drafter STATIC dspark_drafter.cpp dspark_replay.cpp)
target_compile_features(mirage_deepseek_v41_dspark_drafter PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_dspark_drafter PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mirage_deepseek_v41_dspark_drafter PUBLIC mirage_model_runtime_candidate nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_dspark_drafter PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_deepseek_v41_dspark_drafter_test tests/dspark_drafter_test.cpp)
target_link_libraries(mirage_deepseek_v41_dspark_drafter_test PRIVATE
  mirage_deepseek_v41_dspark_drafter nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_dspark_drafter_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(mirage_deepseek_v41_dspark_drafter_test PRIVATE
  MIRAGE_DSPARK_TINY_PLAN_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../../../tests/fixtures/deepseek_v41_dspark/tiny_rank3_plan.json")
add_test(NAME mirage_deepseek_v41_dspark_drafter_test COMMAND mirage_deepseek_v41_dspark_drafter_test)
set_tests_properties(mirage_deepseek_v41_dspark_drafter_test PROPERTIES TIMEOUT 120)
# M9a: the drafter replay/record driver (flat trace + drafts files, the
# recorder's step sequence, acceptance summary, env switch) on the CPU.
add_executable(mirage_deepseek_v41_dspark_replay_test tests/dspark_replay_test.cpp)
target_link_libraries(mirage_deepseek_v41_dspark_replay_test PRIVATE
  mirage_deepseek_v41_dspark_drafter nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_dspark_replay_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_dspark_replay_test COMMAND mirage_deepseek_v41_dspark_replay_test)
set_tests_properties(mirage_deepseek_v41_dspark_replay_test PROPERTIES TIMEOUT 60)

# V4.1 session-state layout (v41_session_state.hpp, V11): exact rollback + aux
# slot; host only. Its sources arrive with V11's patch (either order applies).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/v41_session_state_test.cpp)
  add_executable(mirage_deepseek_v41_session_state_test v41_session_state_test.cpp)
  target_compile_features(mirage_deepseek_v41_session_state_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_session_state_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../deepseek_v4
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/deepseek_v41_ffn/include)
  target_compile_options(mirage_deepseek_v41_session_state_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_deepseek_v41_session_state_test COMMAND mirage_deepseek_v41_session_state_test)
endif()

add_executable(mirage_deepseek_v41_resident_binding_test resident_binding_test.cpp)
target_link_libraries(mirage_deepseek_v41_resident_binding_test PRIVATE mirage_model_runtime_candidate mirage_deepseek_v41_prefill_driver nlohmann_json::nlohmann_json mirage_tp2_serving)
target_compile_options(mirage_deepseek_v41_resident_binding_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_resident_binding_test COMMAND mirage_deepseek_v41_resident_binding_test)

# Cumulative resident diagnostics use only host clocks, JSON and regular files.
add_executable(mirage_deepseek_v41_resident_metrics_test tests/resident_metrics_test.cpp)
target_compile_features(mirage_deepseek_v41_resident_metrics_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v41_resident_metrics_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_resident_metrics_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_resident_metrics_test COMMAND mirage_deepseek_v41_resident_metrics_test)
set_tests_properties(mirage_deepseek_v41_resident_metrics_test PROPERTIES TIMEOUT 30)

# Span LM head staging at TP world N ([N][rows][vocab / N + 1], valid words,
# assembly, usable rows = min over the ranks); host only.
add_executable(mirage_deepseek_v41_span_head_layout_test tests/span_head_layout_test.cpp)
target_compile_features(mirage_deepseek_v41_span_head_layout_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_span_head_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mirage_deepseek_v41_span_head_layout_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_span_head_layout_test COMMAND mirage_deepseek_v41_span_head_layout_test)

# M1 DSpark target trace writer (main_hidden_trace.hpp): header, record and
# token-record byte layout, rotation, fail-closed prefix checks; host only.
add_executable(mirage_deepseek_v41_main_hidden_trace_test tests/main_hidden_trace_test.cpp)
target_compile_features(mirage_deepseek_v41_main_hidden_trace_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_main_hidden_trace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mirage_deepseek_v41_main_hidden_trace_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_main_hidden_trace_test COMMAND mirage_deepseek_v41_main_hidden_trace_test)
set_tests_properties(mirage_deepseek_v41_main_hidden_trace_test PROPERTIES TIMEOUT 30)

add_executable(mirage_deepseek_v41_joint_decode_driver_test tests/joint_decode_driver_test.cpp)
target_link_libraries(mirage_deepseek_v41_joint_decode_driver_test PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_deepseek_v41_joint_decode_driver_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_joint_decode_driver_test COMMAND mirage_deepseek_v41_joint_decode_driver_test)
# J1: the joint verify span driver (several banks' rows in one forward) on a host-only port.
add_executable(mirage_deepseek_v41_joint_verify_driver_test tests/joint_verify_driver_test.cpp)
target_link_libraries(mirage_deepseek_v41_joint_verify_driver_test PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_deepseek_v41_joint_verify_driver_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_joint_verify_driver_test COMMAND mirage_deepseek_v41_joint_verify_driver_test)

add_executable(mirage_deepseek_v41_joint_gate_compare_test tests/joint_gate_compare_test.cpp)
target_link_libraries(mirage_deepseek_v41_joint_gate_compare_test PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_deepseek_v41_joint_gate_compare_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_joint_gate_compare_test COMMAND mirage_deepseek_v41_joint_gate_compare_test)

# Shared production target reader; host-only schema tests and CPU child fixtures.
add_library(mirage_deepseek_v41_target_manifest STATIC target_manifest.cpp pipeline_target.cpp tp_group_target.cpp)
target_compile_features(mirage_deepseek_v41_target_manifest PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_target_manifest PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/deepseek_v41_ffn/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../src)
target_link_libraries(mirage_deepseek_v41_target_manifest PUBLIC nlohmann_json::nlohmann_json mirage_sha256)
target_compile_options(mirage_deepseek_v41_target_manifest PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_deepseek_v41_target_manifest_test tests/target_manifest_test.cpp)
target_link_libraries(mirage_deepseek_v41_target_manifest_test PRIVATE mirage_deepseek_v41_target_manifest mirage_sha256 Threads::Threads)
target_compile_options(mirage_deepseek_v41_target_manifest_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(mirage_deepseek_v41_target_manifest_test PRIVATE
  MIRAGE_TARGET_FIXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/target-schema1.json"
  MIRAGE_NATIVE_TARGET_FIXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../../../tests/fixtures/v41_native_target_schema3.json"
  MIRAGE_LAYOUT_PROBE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../nvfp4/probe.cu")
target_include_directories(mirage_deepseek_v41_target_manifest_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../src)
add_test(NAME mirage_deepseek_v41_target_manifest_test COMMAND mirage_deepseek_v41_target_manifest_test)
set_tests_properties(mirage_deepseek_v41_target_manifest_test PROPERTIES TIMEOUT 180)
# TP4 group target and per-rank admission (tp_group_target.hpp).
add_executable(mirage_deepseek_v41_tp_group_target_test tests/tp_group_target_test.cpp)
target_link_libraries(mirage_deepseek_v41_tp_group_target_test PRIVATE mirage_deepseek_v41_target_manifest mirage_sha256)
target_compile_options(mirage_deepseek_v41_tp_group_target_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(mirage_deepseek_v41_tp_group_target_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../src)
add_test(NAME mirage_deepseek_v41_tp_group_target_test COMMAND mirage_deepseek_v41_tp_group_target_test)
set_tests_properties(mirage_deepseek_v41_tp_group_target_test PROPERTIES TIMEOUT 300)
# A4: the paged Expert pool's serve-side policy (paged_experts.hpp; host-only).
add_executable(mirage_deepseek_v41_paged_experts_test tests/paged_experts_test.cpp)
target_link_libraries(mirage_deepseek_v41_paged_experts_test PRIVATE mirage_deepseek_v41_target_manifest mirage_sha256)
target_compile_options(mirage_deepseek_v41_paged_experts_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(mirage_deepseek_v41_paged_experts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../src
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)
add_test(NAME mirage_deepseek_v41_paged_experts_test COMMAND mirage_deepseek_v41_paged_experts_test)
# S1: the paged rank's decode prefetch policy (host-only header).
add_executable(mirage_deepseek_v41_paged_prefetch_test tests/paged_prefetch_test.cpp)
target_compile_features(mirage_deepseek_v41_paged_prefetch_test PRIVATE cxx_std_20)
target_compile_options(mirage_deepseek_v41_paged_prefetch_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(mirage_deepseek_v41_paged_prefetch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)
add_test(NAME mirage_deepseek_v41_paged_prefetch_test COMMAND mirage_deepseek_v41_paged_prefetch_test)
# Opt in only this integrated test child; standalone generic arithmetic mode
# has no V4.1 reader/header dependency.
target_compile_definitions(mirage_cursor_backend_harness PRIVATE MIRAGE_CURSOR_TARGET_FIXTURE=1)
target_link_libraries(mirage_cursor_backend_harness PRIVATE mirage_deepseek_v41_target_manifest)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_executable(mirage_deepseek_v41_pipeline_target_test tests/pipeline_target_test.cpp)
target_link_libraries(mirage_deepseek_v41_pipeline_target_test PRIVATE mirage_deepseek_v41_target_manifest mirage_model_runtime_candidate mirage_expert_transport)
target_compile_options(mirage_deepseek_v41_pipeline_target_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_pipeline_target_test COMMAND mirage_deepseek_v41_pipeline_target_test)
set_tests_properties(mirage_deepseek_v41_pipeline_target_test PROPERTIES TIMEOUT 180)
target_compile_definitions(mirage_deepseek_v41_pipeline_target_test PRIVATE
  MIRAGE_PIPELINE_TEST_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../../../.."
  MIRAGE_PIPELINE_TEST_PYTHON="${Python3_EXECUTABLE}")
target_include_directories(mirage_deepseek_v41_pipeline_target_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../src)

# Bounded model-private pipeline wire protocol; the same CPU codec backs TCP
# and the optional native RDMA peer. Caller staging is allocated before ready.
add_library(mirage_deepseek_v41_pipeline_protocol STATIC pipeline_protocol.cpp pipeline_link.cpp)
target_compile_features(mirage_deepseek_v41_pipeline_protocol PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_pipeline_protocol PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/deepseek_v41_ffn/include)
target_link_libraries(mirage_deepseek_v41_pipeline_protocol PUBLIC mirage_expert_transport mirage_session_backend_service mirage_sha256)
target_compile_options(mirage_deepseek_v41_pipeline_protocol PRIVATE -Wall -Wextra -Wpedantic -Werror)
foreach(kind IN ITEMS protocol link)
  add_executable(mirage_deepseek_v41_pipeline_${kind}_test tests/pipeline_${kind}_test.cpp)
  target_link_libraries(mirage_deepseek_v41_pipeline_${kind}_test PRIVATE mirage_deepseek_v41_pipeline_protocol Threads::Threads)
  target_compile_options(mirage_deepseek_v41_pipeline_${kind}_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_compile_options(mirage_deepseek_v41_pipeline_${kind}_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_deepseek_v41_pipeline_${kind}_test COMMAND mirage_deepseek_v41_pipeline_${kind}_test)
  set_tests_properties(mirage_deepseek_v41_pipeline_${kind}_test PROPERTIES TIMEOUT 30)
endforeach()

add_executable(mirage_deepseek_v41_pipeline_prefill_test tests/pipeline_prefill_test.cpp)
target_link_libraries(mirage_deepseek_v41_pipeline_prefill_test PRIVATE mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_deepseek_v41_pipeline_prefill_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_pipeline_prefill_test COMMAND mirage_deepseek_v41_pipeline_prefill_test)

# CPU execution/controller code; CUDA session ownership lives in the native target.
add_library(mirage_deepseek_v41_pipeline_serving STATIC pipeline_serving.cpp)
target_link_libraries(mirage_deepseek_v41_pipeline_serving PUBLIC
  mirage_deepseek_v41_pipeline_protocol mirage_deepseek_v41_target_manifest mirage_model_runtime_candidate)
target_compile_options(mirage_deepseek_v41_pipeline_serving PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_deepseek_v41_pipeline_execution_test tests/pipeline_execution_test.cpp)
target_link_libraries(mirage_deepseek_v41_pipeline_execution_test PRIVATE mirage_deepseek_v41_pipeline_serving Threads::Threads)
target_compile_options(mirage_deepseek_v41_pipeline_execution_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_pipeline_execution_test COMMAND mirage_deepseek_v41_pipeline_execution_test)
set_tests_properties(mirage_deepseek_v41_pipeline_execution_test PROPERTIES TIMEOUT 30)

add_executable(mirage_deepseek_v41_pipeline_states_test tests/pipeline_states_test.cpp)
target_link_libraries(mirage_deepseek_v41_pipeline_states_test PRIVATE mirage_deepseek_v41_pipeline_serving)
target_compile_options(mirage_deepseek_v41_pipeline_states_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_pipeline_states_test COMMAND mirage_deepseek_v41_pipeline_states_test)
set_tests_properties(mirage_deepseek_v41_pipeline_states_test PROPERTIES TIMEOUT 30)

# TP2's socket-close probe is Linux-only. The real four-worker replica/ACK
# fixtures run there; the concrete mirrored-bank policy fixture also runs on Mac.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(mirage_deepseek_v41_pipeline_states_test PRIVATE mirage_tp2_serving)
  target_compile_definitions(mirage_deepseek_v41_pipeline_states_test PRIVATE MIRAGE_PIPELINE_REPLICA_TEST=1)
endif()
